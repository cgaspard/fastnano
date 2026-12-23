#!/usr/bin/env python3
"""Does the GPU overlap independent heavy matvecs? independent vs dependent chains; same weights twice (cache effect)."""
import time, mlx.core as mx
def t(fn, n=20, warm=4):
    for _ in range(warm): mx.eval(fn())
    s = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    return (time.perf_counter() - s) / n * 1e3
L = 16
Ws = []
for i in range(L):
    w = mx.random.normal((18432, 3072)) * 0.02
    q = mx.quantize(w, group_size=64, bits=8); mx.eval(q); Ws.append(q)
x = (mx.random.normal((1, 3072))).astype(mx.bfloat16); mx.eval(x)
xs = [(mx.random.normal((1, 3072))).astype(mx.bfloat16) for _ in range(L)]; mx.eval(xs)
MB = 18432 * 3072 * 1.0625 / 1e6
qm = lambda y, q: mx.quantized_matmul(y, q[0], q[1], q[2], transpose=True, group_size=64, bits=8)
def dep():
    y = x
    for q in Ws: y = qm(y, q)[:, :3072] * 0.05
    return y
def indep(): return [qm(xs[i], Ws[i]) for i in range(L)]
def same_twice(): return [qm(xs[j], Ws[i]) for i in range(L // 2) for j in (2 * i, 2 * i + 1)]
def same_all(): return [qm(xs[i], Ws[0]) for i in range(L)]
def batched2(): return [qm(mx.concatenate([xs[2 * i], xs[2 * i + 1]], axis=0), Ws[i]) for i in range(L // 2)]
for name, fn, nmat, nbytes in (('dependent chain, 16 distinct weights', dep, 16, 16), ('independent, 16 distinct weights', indep, 16, 16),
                               ('independent, 8 weights each used twice (adjacent)', same_twice, 16, 8), ('independent, 1 weight used 16 times', same_all, 16, 1),
                               ('8 weights, 2 rows batched', batched2, 8, 8)):
    ms = t(fn)
    print(f'{name:52s}: {ms:7.3f} ms  -> {ms/nmat*1e3:6.1f} us per matvec; unique-byte rate {nbytes*MB/ms:6.1f} GB/s; total-byte rate {nmat*MB/ms:6.1f} GB/s')
