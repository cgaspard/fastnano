#!/usr/bin/env python3
"""Per-dispatch floor in MLX Metal: chains of tiny dependent ops / custom kernels."""
import time, mlx.core as mx
def t(fn, n=30, warm=5):
    for _ in range(warm): mx.eval(fn())
    s = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    return (time.perf_counter() - s) / n * 1e3
x = mx.random.normal((3072,)).astype(mx.bfloat16); mx.eval(x)
for N in (1, 10, 100, 400, 1600):
    def chain():
        y = x
        for i in range(N): y = y * 1.0001
        return y
    ms = t(chain)
    print(f'builtin mul chain N={N:5d}: {ms:8.3f} ms  -> {ms/N*1e3:7.2f} us/op')
k = mx.fast.metal_kernel(name='tiny', input_names=['a'], output_names=['o'], source='uint i = thread_position_in_grid.x; o[i] = a[i] * bfloat(1.0001f);')
for N in (1, 10, 100, 400):
    def chain():
        y = x
        for i in range(N): y = k(inputs=[y], grid=(3072, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(3072,)], output_dtypes=[mx.bfloat16])[0]
        return y
    ms = t(chain)
    print(f'custom kernel chain N={N:5d}: {ms:8.3f} ms  -> {ms/N*1e3:7.2f} us/op')
# independent ops (no dependency chain)
for N in (100, 400):
    def fan():
        return [x * (1.0 + i * 1e-6) for i in range(N)]
    ms = t(fan)
    print(f'builtin independent N={N:5d}: {ms:8.3f} ms  -> {ms/N*1e3:7.2f} us/op')
# medium matvec chain: 3072x3072 fp16 (18.9 MB)
W = mx.random.normal((3072, 3072)).astype(mx.bfloat16); mx.eval(W)
for N in (1, 8, 32):
    def chain():
        y = x
        for i in range(N): y = (W @ y) * 0.01
        return y
    ms = t(chain)
    print(f'bf16 3072^2 matvec chain N={N:3d}: {ms:8.3f} ms -> {ms/N*1e3:7.1f} us/op  ({18.87e6*N/ms/1e6:.0f} GB/s)')
