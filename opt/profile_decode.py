#!/usr/bin/env python3
"""Where does a single-token decode pass spend its time? Times groups of sub-modules in isolation (steady state, one eval per pass)."""
import sys, time, mlx.core as mx, numpy as np
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5.moe import MistralLatentMoE
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1
cache = lm.make_cache()
ids = mx.random.randint(1000, 200000, (1, 64))
mx.eval(lm(ids, cache=cache).logits)
for _ in range(4): mx.eval(lm(mx.array([[5]]), cache=cache).logits)
def flat(xs):
    r = []
    for x in xs:
        if isinstance(x, (list, tuple)): r.extend(flat(x))
        elif x is not None: r.append(x)
    return r
def timeit(fn, n=30, warm=5):
    for _ in range(warm): mx.eval(flat(fn()))
    t = time.perf_counter()
    for _ in range(n): mx.eval(flat(fn()))
    return (time.perf_counter() - t) / n * 1e3
tok = mx.array([[7] * B]) if B > 1 else mx.array([[7]])
def full():
    return [lm(tok, cache=cache).logits]
def nohead():
    return [lm(tok, cache=cache, skip_logits=True).logits]
t_full = timeit(full); t_nohead = timeit(nohead)
print(f'rows={B}  full pass {t_full:.2f} ms   without head {t_nohead:.2f} ms   => head {t_full - t_nohead:.2f} ms')
x = (mx.random.normal((1, B, 3072)) * 0.5).astype(mx.bfloat16); streams = mx.broadcast_to(x[:, :, None], (1, B, 3, 3072)); mx.eval(x, streams)
layers = lm.model.layers
gdp = [(l, c) for l, c in zip(layers, cache) if l.is_linear_attention]
att = [(l, c) for l, c in zip(layers, cache) if not l.is_linear_attention]
moe = [l for l in layers if isinstance(l.mlp, MistralLatentMoE)]
ffn = [l for l in layers if l.mlp is not None and not isinstance(l.mlp, MistralLatentMoE)]
res = {}
res['gdp mixers x%d' % len(gdp)] = timeit(lambda: [l.self_attn(x, cache=c) for l, c in gdp])
res['gdp wqkv_gate only'] = timeit(lambda: [l.self_attn.wqkv_gate(x) for l, c in gdp])
res['gdp o_proj only'] = timeit(lambda: [l.self_attn.o_proj(x[..., :1536]) for l, c in gdp])
res['sparse attention x%d' % len(att)] = timeit(lambda: [l.self_attn(x, cache=c, mask=None)[0] for l, c in att])
res['moe (all) x%d' % len(moe)] = timeit(lambda: [l.mlp(x, x) for l in moe])
res['  moe shared experts only'] = timeit(lambda: [l.mlp.shared_experts(x) for l in moe])
res['  moe route (gate+topk)'] = timeit(lambda: [l.mlp._route(x) for l in moe])
res['  moe latent down+up'] = timeit(lambda: [l.mlp.routed_expert_up_proj(l.mlp.routed_expert_down_proj(x)) for l in moe])
def routed():
    outs = []
    for l in moe:
        inds, w = l.mlp._route(x); outs.append(l.mlp.switch_mlp(l.mlp.routed_expert_down_proj(x), inds, scores=w, weighted_sum=True))
    return outs
res['  moe route+down+routed experts'] = timeit(routed)
res['dense ffn x%d' % len(ffn)] = timeit(lambda: [l.mlp(x) for l in ffn])
res['wide residual read+write x72'] = timeit(lambda: [l.attention_wide_residual.write(streams, l.attention_wide_residual.read_normed(streams, l.input_layernorm)) for l in layers] +
                                             [l.ffn_wide_residual.write(streams, l.ffn_wide_residual.read_normed(streams, l.post_attention_layernorm)) for l in layers if l.mlp is not None])
h32 = x.astype(mx.float32)
res['lm head'] = timeit(lambda: [lm._project_logits(x)])
tot = 0
for k, v in res.items():
    print(f'  {k:36s} {v:7.3f} ms'); 
main = ['gdp mixers x%d' % len(gdp), 'sparse attention x%d' % len(att), 'moe (all) x%d' % len(moe), 'dense ffn x%d' % len(ffn), 'wide residual read+write x72', 'lm head']
print(f'  sum of main groups {sum(res[k] for k in main):.2f} ms vs full pass {t_full:.2f} ms')
