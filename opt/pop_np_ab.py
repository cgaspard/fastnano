#!/usr/bin/env python3
"""Serial time of the popcount block screen by number of magnitude planes, and of the x-planes kernel."""
import os, sys, time, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
from fastnano import draft as FD
H = np.load(OPT + '/val/mtp_hidden.npy'); xs = [mx.array(H[i]).astype(mx.bfloat16) for i in range(0, 640, 10)]; mx.eval(xs)
bits, params = FD.build_planes(head); nblk = head.weight.shape[0] // 64
zero = lambda dep: (dep.reshape(-1)[:1] > 0).astype(mx.bfloat16) * 0
def timeit(step, n=len(xs), reps=12):
    def chain():
        dep = mx.zeros((1,), dtype=mx.float32)
        for i in range(n): dep = step(i, dep)
        return dep
    mx.eval(chain()); best = 1e9
    for _ in range(reps):
        g = chain(); t0 = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t0)
    return best / n * 1e6
base = timeit(lambda i, dep: (xs[i] + zero(dep))[:1].astype(mx.float32))
k1, _ = FD._kernels(64, 64)
t = timeit(lambda i, dep: k1(inputs=[(xs[i] + zero(dep)).astype(mx.float32), bits, params], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, nblk)], output_dtypes=[mx.float32])[0]) - base
print(f'float screen incl. cast: {t:.1f} us', flush=True)
for NP in (8, 9, 10, 11, 12, 13):
    kx, kp = FD._pop_kernels(64, NP, 256.0 / 2 ** NP)
    def xp(i, dep):
        return kx(inputs=[xs[i] + zero(dep)], grid=(3072, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(NP * 96,), (96,), (3072,)], output_dtypes=[mx.uint32, mx.float32, mx.float32])
    t_x = timeit(lambda i, dep: xp(i, dep)[1]) - base
    def both(i, dep):
        planes, wsum, x = xp(i, dep)
        return kp(inputs=[planes, wsum, bits, params], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, nblk)], output_dtypes=[mx.float32])[0]
    t_b = timeit(both) - base
    print(f'NP {NP:2d}: x-planes kernel {t_x:5.1f} us; planes + popcount screen {t_b:6.1f} us', flush=True)
