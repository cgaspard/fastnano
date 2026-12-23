#!/usr/bin/env python3
"""Correctness + speed of the sparse column-major down projection vs oMLX's dense fused kernels, on real captured decode inputs."""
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
NR = 4
CAP = True
out = lm(mx.array([ids[200:200 + NR]]), cache=cache); mx.eval(out.logits, [c[1:] for c in cap])
CAP = False
print('captured layers', len(cap), 'x', cap[0][1].shape, cap[0][1].dtype, 'idx', cap[0][2].shape, cap[0][2].dtype, 'scores', cap[0][3].dtype, 'y', cap[0][4].shape)
t = time.perf_counter(); T = {}
for (mod, x, idx, sc, y) in cap:
    wt, st = K.transpose_mxfp4(mod.w2.weight, mod.w2.scales); mx.eval(wt, st); T[id(mod)] = (wt, st); mx.clear_cache()
print(f'transposed {len(T)} layers in {time.perf_counter()-t:.1f}s, wt {wt.shape} {wt.dtype} st {st.shape}; active mem {mx.get_active_memory()/1e9:.1f} GB')
def dense(mod, x, idx, sc):
    x5 = mx.expand_dims(x, (-2, -3))
    h = mxfp4_relu2(x5, mod.w1.weight, mod.w1.scales, idx, mod.clamp_scale)
    return mxfp4_w2_weighted_sum(h, mod.w2.weight, mod.w2.scales, idx, sc)
def sparse(mod, x, idx, sc):
    h, mask = K.relu2_mask(x, mod.w1.weight, mod.w1.scales, idx, mod.clamp_scale)
    wt, st = T[id(mod)]
    return K.w2t_sparse_weighted_sum(h, mask, wt, st, idx, sc)
# correctness
worst = 0; exact = tot = 0; dens = []
for (mod, x, idx, sc, y) in cap:
    yd = dense(mod, x, idx, sc); ys = sparse(mod, x, idx, sc)
    h, mask = K.relu2_mask(x, mod.w1.weight, mod.w1.scales, idx, mod.clamp_scale)
    hd = mxfp4_relu2(mx.expand_dims(x, (-2, -3)), mod.w1.weight, mod.w1.scales, idx, mod.clamp_scale).reshape(-1, 4096)
    mx.eval(yd, ys, h, mask, hd)
    a = np.array(yd.astype(mx.float32)).ravel(); b = np.array(ys.astype(mx.float32)).ravel(); ref = np.array(y.astype(mx.float32)).ravel()
    assert np.array_equal(np.array(h.astype(mx.float32)), np.array(hd.astype(mx.float32))), 'h mismatch'
    hb = np.array(h.astype(mx.float32)) != 0; mk = np.array(mask); bits = ((mk[..., None] >> np.arange(32, dtype=np.uint32)) & 1).reshape(hb.shape).astype(bool)
    assert np.array_equal(hb, bits), 'mask mismatch'
    dens.append(hb.mean())
    scale = np.abs(a).max(); worst = max(worst, np.abs(a - b).max() / scale); exact += (a == b).sum(); tot += a.size
    assert np.array_equal(a, ref), 'dense recompute != captured'
print(f'correctness: h and mask identical; live density mean {np.mean(dens):.3f}; outputs bit-identical on {100*exact/tot:.2f}% of values, worst |diff|/max|y| = {worst:.2e}')
def timeit(fn, rows, n=40, warm=8):
    args = [(mod, x[:, :rows], idx[:, :rows], sc[:, :rows]) for (mod, x, idx, sc, y) in cap]
    for _ in range(warm): mx.eval([fn(*a) for a in args])
    t = time.perf_counter()
    for _ in range(n): mx.eval([fn(*a) for a in args])
    return (time.perf_counter() - t) / n * 1e3
for rows in (1, 2, 4):
    td = timeit(dense, rows); ts = timeit(sparse, rows)
    print(f'rows={rows}: routed experts x28 layers  dense {td:.3f} ms   sparse {ts:.3f} ms   ({td/ts:.2f}x, saves {td-ts:.3f} ms/pass)')
