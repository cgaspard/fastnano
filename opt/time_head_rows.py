#!/usr/bin/env python3
"""Serial time of the screened output head for 1-4 input rows (real head inputs), split into screen and refine, and the
number of tokens the refine recomputes; screen variants R (weight rows per simdgroup) x TG (threadgroup size)."""
import os, sys, time, math, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
from fastnano import head as FH
H = np.load(OPT + '/val/head_hidden.npy').astype(np.float32); print('head inputs', H.shape)
MARGIN = -math.log(0.005) + FH.DELTA
planes = FH.build_planes(head)
zero = lambda dep: (dep.reshape(-1)[:1] > 0).astype(mx.float32) * 0
def timeit(step, n, reps=8):
    def chain():
        dep = mx.zeros((1,), dtype=mx.float32)
        for i in range(n): dep = step(i, dep)
        return dep
    mx.eval(chain()); best = 1e9
    for _ in range(reps):
        g = chain(); t0 = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t0)
    return best / n * 1e6
N = 48
for M in (1, 2, 3, 4):
    xs = [mx.array(H[i * M:(i + 1) * M]).reshape(1, M, 3072) for i in range(N)]; mx.eval(xs)
    base = timeit(lambda i, dep: (xs[i] + zero(dep)).reshape(-1)[:1], N)
    full = timeit(lambda i, dep: FH.screened_logits(head, xs[i] + zero(dep), MARGIN).reshape(-1)[:1], N) - base
    scr = timeit(lambda i, dep: FH.screen(xs[i] + zero(dep), *planes).reshape(-1)[:1], N) - base
    cnt = []
    for i in range(N):
        p = FH.screen(xs[i], *planes); thr = p.max(axis=-1, keepdims=True) - MARGIN
        cnt.append(np.array((p >= thr).sum(axis=-1)))
    cnt = np.concatenate(cnt)
    line = f'{M} row(s): screened head {full:7.1f} us (screen {scr:7.1f}, refine + max {full - scr:6.1f}); tokens recomputed per row: mean {cnt.mean():.0f} median {np.median(cnt):.0f} p90 {np.percentile(cnt, 90):.0f} max {cnt.max()}'
    var = []
    for r in (1, 2, 3, 4):
        for tg in (32, 64, 128):
            try:
                t = timeit(lambda i, dep: FH.screen(xs[i] + zero(dep), *planes, r=r, tg=tg).reshape(-1)[:1], N, reps=4) - base
                var.append((t, r, tg))
            except Exception as e:
                var.append((9e9, r, tg))
    var.sort()
    print(line + ' | screen variants (us, R, TG): ' + ', '.join(f'{t:.0f}/{r}/{tg}' for t, r, tg in var[:5]), flush=True)
print('screen bytes: nibble plane', planes[0].nbytes / 1e6, 'MB + scales/biases', (planes[1].nbytes + planes[2].nbytes) / 1e6, 'MB -> at 520 GB/s', (planes[0].nbytes + planes[1].nbytes + planes[2].nbytes) / 520e9 * 1e6, 'us')
