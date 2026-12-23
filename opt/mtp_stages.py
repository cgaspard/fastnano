#!/usr/bin/env python3
"""Serial GPU time of the row-selected MTP fold by stage (prefixes of the computation), on real loop states."""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
from mlx_lm.models.base import create_attention_mask
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT, mtpfold as MF
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
RT.opts['spec'] = False
rec = []; N = {'n': 0}
orig = RT._ORIG['chain']
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    N['n'] += 1
    if N['n'] >= 20 and int(committed.shape[0]) == 2 and len(rec) < 24 and N['n'] % 3 == 0:
        mdl = gen_batch.model; lang = bg._mtp_language_model(mdl)
        bg._mtp_head_trim_to(state.mtp_cache, state.hist_offset)
        hr = bg._head_input(mdl, hidden_rows); emb = lang.model.embed_tokens(committed.reshape(1, 2)); mx.eval(hr, emb)
        clones = [bg._clone_mtp_head_cache(state.mtp_cache) for _ in range(8)]
        for cl in clones: mx.eval([c.keys for c in cl], [c.values for c in cl])
        rec.append((lang, hr, emb, clones, [c.offset for c in clones[0]]))
    return orig(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
RT._ORIG['chain'] = chain
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
for case in ('story', 'code'):
    LB.generate(adapter, LB.encode(proc, LB.PROMPTS[case]), 160, 5); N['n'] = 0
mtp = rec[0][0].mtp; layer = mtp.layers[0]; one = mx.array([1])
def reset(i, k):
    for c, off in zip(rec[i][3][k], rec[i][4]): c.offset = off
def stage(upto):
    def f(lang, emb, hr, cl):
        e = mtp.norm_e(emb); h = mtp.norm_h(hr)
        if upto == 'norms': return e + h
        x = mtp.eagle_linear(mx.concatenate([e, h], axis=-1))
        if upto == 'eagle': return x
        mask = create_attention_mask(x, cl[0]); xn = layer.input_layernorm(x)
        attn_out, _ = layer.self_attn(xn, mask=mask, cache=cl[0:2])
        if upto == 'attn': return attn_out
        x1 = mx.take(x, one, axis=1); res1 = x1 + mx.take(attn_out, one, axis=1)
        nf = layer.post_attention_layernorm(res1); ri = layer.mlp.shortcut_norm(x1)
        if upto == 'prenorm': return nf + ri
        ffn = layer.mlp(nf, ri)
        if upto == 'mlp': return ffn
        return mtp.norm(res1 + ffn)
    return f
def timeit(fn, k, reps=10):
    best = 1e9
    for r in range(reps):
        for i in range(len(rec)): reset(i, k)
        dep = mx.zeros((1,), dtype=rec[0][1].dtype)
        for i in range(len(rec)):
            lang, hr, emb, clones, offs = rec[i]
            dep = fn(lang, emb, hr + 0 * dep.reshape(-1)[:1], clones[k])
        t0 = time.perf_counter(); mx.eval(dep); best = min(best, time.perf_counter() - t0)
    return best / len(rec) * 1e6
base = timeit(lambda lang, emb, hr, cl: hr[..., :1], 0)
prev = 0.0
for k, name in enumerate(('norms', 'eagle', 'attn', 'prenorm', 'mlp', 'all')):
    t = timeit(stage(name), k + 1) - base
    print(f'up to {name:8s}: {t:6.1f} us  (+{t - prev:6.1f})'); prev = t
# MoE parts: which modules, how long each
mlp = layer.mlp
print('MoE class:', type(mlp).__name__, '| patched call:', type(mlp).__call__.__qualname__, type(mlp).__call__.__module__)
