#!/usr/bin/env python3
"""Raw GPU streaming-read bandwidth with a minimal custom kernel (sum of uint4 words), various chunk sizes per simdgroup."""
import time, numpy as np, mlx.core as mx
GB = 8
N = GB * (1 << 30) // 4            # uint32 words
a = mx.random.randint(0, 1 << 30, (N // 1024, 1024)).astype(mx.uint32); mx.eval(a)
SRC = """
    constexpr uint CH = %(CH)d;                     // uint4 per lane per chunk
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint sgid = thread_position_in_grid.x >> 5;
    const device uint4* p = (const device uint4*)a + size_t(sgid) * (32 * CH) + lane;
    uint4 s = uint4(0u);
    for (uint i = 0; i < CH; ++i) s += p[size_t(i) * 32];
    uint t = s.x + s.y + s.z + s.w;
    t = simd_sum(t);
    if (lane == 0) out[sgid] = t;
"""
def make(ch, tg):
    k = mx.fast.metal_kernel(name=f'bw_{ch}_{tg}', input_names=['a'], output_names=['out'], source=SRC % {'CH': ch})
    nsg = (N // 4) // (32 * ch)
    return lambda: k(inputs=[a], grid=(nsg * 32, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(nsg,)], output_dtypes=[mx.uint32])[0]
for ch in (4, 16, 64, 256, 1024):
    for tg in (32, 128, 512):
        f = make(ch, tg)
        for _ in range(2): mx.eval(f())
        ts = []
        for _ in range(6):
            t = time.perf_counter(); mx.eval(f()); ts.append(time.perf_counter() - t)
        dt = min(ts)
        print(f'chunk {ch*512:8d} B per simdgroup, tg {tg:3d}: {dt*1e3:7.2f} ms for {GB} GB -> {GB*1.0737/dt:6.0f} GB/s', flush=True)
t = time.perf_counter(); s = mx.sum(a); mx.eval(s); print(f'mx.sum: {GB*1.0737/(time.perf_counter()-t):.0f} GB/s')
