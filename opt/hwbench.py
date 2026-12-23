# Raw hardware capability probes on the M5 Max GPU through MLX (no model): streaming bandwidth, GEMM TFLOPS, quantized GEMV/GEMM.
import time, sys, mlx.core as mx
def bench(fn, reps=5, warm=2):
    for _ in range(warm): mx.eval(fn())
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); mx.eval(fn()); ts.append(time.perf_counter() - t)
    return min(ts)
print('mlx', mx.__version__, mx.device_info()['device_name'])
# 1. streaming read bandwidth
for dt, nbytes in ((mx.uint8, 1), (mx.float16, 2), (mx.float32, 4)):
    rows = 8; n = int(1e9) // nbytes
    a = mx.ones((rows, n), dtype=dt); mx.eval(a)
    t = bench(lambda: mx.sum(a) if dt != mx.uint8 else mx.max(a))
    print(f'stream reduce {dt}: {8e9/t/1e9:7.1f} GB/s')
    del a
# 2. GEMM
for dt in (mx.float16, mx.float32, mx.bfloat16):
    for (m, k, n) in ((2048, 3072, 3072), (2048, 3072, 9216), (512, 3072, 9216), (4096, 3072, 9216), (40, 768, 4096)):
        x = mx.random.normal((m, k)).astype(dt); w = mx.random.normal((n, k)).astype(dt); mx.eval(x, w)
        try:
            t = bench(lambda: x @ w.T)
            print(f'gemm {str(dt):16s} {m}x{k} @ {k}x{n}: {2*m*k*n/t/1e12:7.2f} TFLOP/s  ({t*1e3:.2f} ms)')
        except Exception as e:
            print('gemm', dt, 'failed', str(e)[:80])
# 3. GEMV bandwidth, batch 1, stack of 16 distinct matrices (fp16 / q8 / mxfp4)
R = 16; n, k = 9216, 3072
ws = [mx.random.normal((n, k)).astype(mx.float16) for _ in range(R)]; x1 = mx.random.normal((1, k)).astype(mx.float16); mx.eval(ws, x1)
t = bench(lambda: [x1 @ w.T for w in ws]); print(f'gemv fp16 b1: {R*n*k*2/t/1e9:7.1f} GB/s weights ({t*1e3/R:.3f} ms/matrix)')
for mode, bits, gs in (('affine', 8, 64), ('affine', 8, 32), ('affine', 4, 64), ('mxfp8', 8, 32), ('mxfp4', 4, 32)):
    try:
        qs = [mx.quantize(w.astype(mx.float32), group_size=gs, bits=bits, mode=mode) for w in ws]; mx.eval(qs)
        nb = sum(sum(p.nbytes for p in q) for q in qs)
        def run(xx):
            return [mx.quantized_matmul(xx, *q, transpose=True, group_size=gs, bits=bits, mode=mode) if len(q) == 3
                    else mx.quantized_matmul(xx, q[0], q[1], transpose=True, group_size=gs, bits=bits, mode=mode) for q in qs]
        t = bench(lambda: run(x1)); print(f'qgemv {mode}{bits}/g{gs} b1: {nb/t/1e9:7.1f} GB/s weights ({t*1e3/R:.3f} ms/matrix, {nb/R/1e6:.1f} MB each)')
        for m in (4, 2048):
            xb = mx.random.normal((m, k)).astype(mx.float16); mx.eval(xb)
            t = bench(lambda: run(xb), reps=3, warm=1); print(f'   qgemm {mode}{bits}/g{gs} b{m}: {R*2*m*n*k/t/1e12:7.2f} TFLOP/s ({t*1e3/R:.3f} ms/matrix)')
    except Exception as e:
        print('q', mode, bits, 'failed:', str(e)[:120])
