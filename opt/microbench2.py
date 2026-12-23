#!/usr/bin/env python3
"""Cost of tiny dependent ops interleaved between heavy bandwidth-bound matvecs (does the GPU lose its ramp?)."""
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
bytes_per = 18432 * 3072 * 1.0625
k = mx.fast.metal_kernel(name='tiny2', input_names=['a'], output_names=['o'], source='uint i = thread_position_in_grid.x; o[i] = bfloat(float(a[i]) * 1.0001f);')
def tiny_custom(y): return k(inputs=[y], grid=(3072, 1, 1), threadgroup=(256, 1, 1), output_shapes=[y.shape], output_dtypes=[mx.bfloat16])[0]
def chain(K, kind):
    def f():
        y = x
        for (wq, sc, bi) in Ws:
            z = mx.quantized_matmul(y, wq, sc, bi, transpose=True, group_size=64, bits=8)   # (1, 18432)
            y = z[:, :3072] * 0.05
            for _ in range(K):
                y = (y * 1.0001) if kind == 'builtin' else tiny_custom(y)
        return y
    return f
base = None
for kind in ('builtin', 'custom'):
    for K in (0, 2, 5, 10, 20, 40):
        ms = t(chain(K, kind))
        if base is None: base = ms
        print(f'{kind:8s} K={K:3d} tiny ops between heavy matvecs: {ms:7.3f} ms total  ({ms/L*1e3:6.1f} us/layer; heavy alone {bytes_per/ (base/L*1e-3)/1e9:5.0f} GB/s)  => {(ms-base)/max(1,L*K)*1e3:6.2f} us per tiny op')
