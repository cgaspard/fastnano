#!/usr/bin/env python3
"""In-chain timing of routed-expert variants (real varying tokens, 1..R rows)."""
import sys, time, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as M
from omlx.patches.mistral_large5.kernels import mxfp4_relu2, mxfp4_w2_weighted_sum
from fastnano import kernels as K, overlay
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
print('wired limit GB', mx.device_info()['max_recommended_working_set_size'] / 1e9, 'mem GB', mx.device_info()['memory_size'] / 1e9)
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load('val/gen_story.npy').tolist() + np.load('val/gen_code.npy').tolist()
ROWS = [int(r) for r in (sys.argv[2] if len(sys.argv) > 2 else '1,3').split(',')]
def reset():
    for l in lm.model.layers:
        for k in [k for k in l.__dict__ if k.startswith('_gdp_block_')]: object.__delattr__(l, k)
def time_rows(rows, n=40):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits); pos = 256; ts = []
    for i in range(n + 6):
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        if pos + rows >= len(ids): pos = 256
        t = time.perf_counter(); out = lm(toks, cache=cache, return_hidden=(rows > 1)); mx.eval(out.logits); dt = time.perf_counter() - t
        if i >= 6: ts.append(dt)
    return np.percentile(ts, 25) * 1e3
orig = M.SwitchClampedReLU2MLP.__call__
overlay.install(model, sparse_w2=True)
T = overlay._W2T
orig = overlay._ORIG['switch_call']
def mk(variant, nb=4):
    def call(self, x, indices, scores=None, weighted_sum=False):
        if not (weighted_sum and x.ndim == 3 and x.shape[0] * x.shape[1] <= 16 and id(self) in T): return orig(self, x, indices, scores=scores, weighted_sum=weighted_sum)
        w, w2 = self.w1, self.w2
        b, t = indices.shape[:2]; m = b * t
        if variant == 'none':
            return x * scores[..., :1].astype(mx.bfloat16)
        h, mask = K.relu2_mask(x, w.weight, w.scales, indices, self.clamp_scale)
        if variant == 'w1only':
            return (h.reshape(m, 10, 4096)[:, 0, :768] * mask[:m, :1].astype(mx.bfloat16)).reshape(b, t, 768)
        if variant == 'noreduce':
            g = 128 // nb
            kk = K._kernel2(f"fn_mxfp4_w2t_sparse_v2_nb{nb}", ("h", "mask", "wt", "st", "indices", "scores"), ("partial",), K._W2T_SPARSE_V2 % {"NB": nb})
            partial = kk(inputs=[h, mask, *T[id(self)], indices, scores], grid=(32 * g, m * 10, 1), threadgroup=(32, 1, 1), output_shapes=[(m * 10 * g, 768)], output_dtypes=[mx.float32])[0]
            return partial.reshape(m, 10 * g, 768)[:, 0].astype(mx.bfloat16).reshape(b, t, 768)
        if variant == 'mask+dense':
            return mxfp4_w2_weighted_sum(h.reshape(*indices.shape, 1, 4096), w2.weight, w2.scales, indices, scores)
        if variant == 'v3':
            return K.w2t_sparse_v3(h, mask, *T[id(self)], indices, scores, nb=nb)
        return K.w2t_sparse_v2(h, mask, *T[id(self)], indices, scores, nb=nb)
    return call
variants = [('orig', orig), ('v3 nb4', mk('v3', 4)), ('v3 nb8', mk('v3', 8)), ('v3 nb16', mk('v3', 16)), ('v2nb4 noreduce', mk('noreduce', 4))]
res = {}
for rnd in range(3):
    for name, fn in variants:
        M.SwitchClampedReLU2MLP.__call__ = fn; reset()
        for r in ROWS: res.setdefault((name, r), []).append(time_rows(r, n=30))
for r in ROWS:
    b = min(res[('orig', r)])
    for name, _ in variants:
        v = res[(name, r)]
        print(f'rows={r} {name:12s}: best {min(v):.3f} ms  (rounds {" ".join(f"{x:.2f}" for x in v)})  vs orig {min(v)-b:+.3f}')
