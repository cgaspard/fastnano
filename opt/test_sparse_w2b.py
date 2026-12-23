#!/usr/bin/env python3
"""Finer timing: w1 kernel alone, dense w2 alone, sparse w2 variants alone (28 layers x REP in one eval)."""
import sys, time, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as M
from omlx.patches.mistral_large5.kernels import mxfp4_relu2, mxfp4_w2_weighted_sum
from fastnano import kernels as K
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load('val/gen_code.npy').tolist()
cap = []
orig = M.SwitchClampedReLU2MLP.__call__
def wrapped(self, x, indices, scores=None, weighted_sum=False):
    y = orig(self, x, indices, scores=scores, weighted_sum=weighted_sum)
    if CAP: cap.append((self, x, indices, scores, y))
    return y
M.SwitchClampedReLU2MLP.__call__ = wrapped
CAP = False
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:200]]), cache=cache).logits)
NR = 8
CAP = True
out = lm(mx.array([ids[200:200 + NR]]), cache=cache); mx.eval(out.logits, [c[1:] for c in cap])
CAP = False
T = {}
for (mod, x, idx, sc, y) in cap:
    wt, st = K.transpose_mxfp4(mod.w2.weight, mod.w2.scales); mx.eval(wt, st); T[id(mod)] = (wt, st); mx.clear_cache()
H = {}
def prep(rows):
    H.clear()
    for (mod, x, idx, sc, y) in cap:
        xr, ir, sr = x[:, :rows], idx[:, :rows], sc[:, :rows]
        h, mask = K.relu2_mask(xr, mod.w1.weight, mod.w1.scales, ir, mod.clamp_scale)
        hd = mxfp4_relu2(mx.expand_dims(xr, (-2, -3)), mod.w1.weight, mod.w1.scales, ir, mod.clamp_scale)
        mx.eval(h, mask, hd); H[id(mod)] = (xr, ir, sr, h, mask, hd)
REP = 4
def timeit(fn, n=20, warm=4):
    def run(): mx.eval([fn(mod) for _ in range(REP) for (mod, *_ ) in cap])
    for _ in range(warm): run()
    t = time.perf_counter()
    for _ in range(n): run()
    return (time.perf_counter() - t) / n / REP * 1e3
def w1_dense(mod):
    xr, ir, sr, h, mask, hd = H[id(mod)]; return mxfp4_relu2(mx.expand_dims(xr, (-2, -3)), mod.w1.weight, mod.w1.scales, ir, mod.clamp_scale)
def w1_mask(mod):
    xr, ir, sr, h, mask, hd = H[id(mod)]; return K.relu2_mask(xr, mod.w1.weight, mod.w1.scales, ir, mod.clamp_scale)[0]
def w2_dense(mod):
    xr, ir, sr, h, mask, hd = H[id(mod)]; return mxfp4_w2_weighted_sum(hd, mod.w2.weight, mod.w2.scales, ir, sr)
def w2_v1(mod):
    xr, ir, sr, h, mask, hd = H[id(mod)]; return K.w2t_sparse_weighted_sum(h, mask, *T[id(mod)], ir, sr)
def w2_v2(nb):
    def f(mod):
        xr, ir, sr, h, mask, hd = H[id(mod)]; return K.w2t_sparse_v2(h, mask, *T[id(mod)], ir, sr, nb=nb)
    return f
# correctness of v2
prep(4); worst = 0; same = tot = 0
for (mod, x, idx, sc, y) in cap:
    a = np.array(w2_dense(mod).astype(mx.float32)).ravel(); b = np.array(w2_v2(4)(mod).astype(mx.float32)).ravel()
    worst = max(worst, np.abs(a - b).max() / np.abs(a).max()); same += (a == b).sum(); tot += a.size
print(f'v2 vs dense: identical {100*same/tot:.3f}% of bf16 outputs, worst rel diff {worst:.2e}')
for rows in (1, 2, 4, 8):
    prep(rows)
    r = {'w1 dense': timeit(w1_dense), 'w1 +mask': timeit(w1_mask), 'w2 dense': timeit(w2_dense), 'w2 v1': timeit(w2_v1)}
    for nb in (1, 2, 4, 8, 16, 32): r[f'w2 v2 nb{nb}'] = timeit(w2_v2(nb))
    print(f'rows={rows}: ' + '  '.join(f'{k} {v:.3f}' for k, v in r.items()) + '   (ms per 28 layers)')
