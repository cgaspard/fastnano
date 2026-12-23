#!/usr/bin/env python3
"""Cold-cache isolated timing: random expert ids every iteration (real h/mask), dense vs sparse variants."""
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
CAP = True
out = lm(mx.array([ids[200:204]]), cache=cache); mx.eval(out.logits, [c[1:] for c in cap])
CAP = False
T = {}
for (mod, x, idx, sc, y) in cap:
    wt, st = K.transpose_mxfp4(mod.w2.weight, mod.w2.scales); mx.eval(wt, st); T[id(mod)] = (wt, st); mx.clear_cache()
rng = np.random.default_rng(0)
def bench(kind, rows, n=30, warm=5, nb=4):
    data = []
    for (mod, x, idx, sc, y) in cap:
        xr, sr = x[:, :rows], sc[:, :rows]
        h, mask = K.relu2_mask(xr, mod.w1.weight, mod.w1.scales, idx[:, :rows], mod.clamp_scale); mx.eval(h, mask)
        data.append((mod, xr, sr, h, mask))
    def run():
        outs = []
        for (mod, xr, sr, h, mask) in data:
            ir = mx.array(np.stack([rng.choice(512, 10, replace=False) for _ in range(rows)])[None].astype(np.uint32))
            if kind == 'w1': outs.append(mxfp4_relu2(mx.expand_dims(xr, (-2, -3)), mod.w1.weight, mod.w1.scales, ir, mod.clamp_scale))
            elif kind == 'dense': outs.append(mxfp4_w2_weighted_sum(h.reshape(1, rows, 10, 1, 4096), mod.w2.weight, mod.w2.scales, ir, sr))
            elif kind == 'v1': outs.append(K.w2t_sparse_weighted_sum(h, mask, *T[id(mod)], ir, sr))
            else: outs.append(K.w2t_sparse_v2(h, mask, *T[id(mod)], ir, sr, nb=nb))
        mx.eval(outs)
    for _ in range(warm): run()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); run(); ts.append(time.perf_counter() - t)
    return np.percentile(ts, 25) * 1e3
for rows in (1, 2, 4):
    r = {'w1': bench('w1', rows), 'w2 dense': bench('dense', rows), 'v1': bench('v1', rows)}
    for nb in (2, 4, 8, 16): r[f'v2 nb{nb}'] = bench('v2', rows, nb=nb)
    print(f'COLD rows={rows}: ' + '  '.join(f'{k} {v:.3f}' for k, v in r.items()) + '  (ms per 28 layers, incl ~0.3 eval overhead)', flush=True)
