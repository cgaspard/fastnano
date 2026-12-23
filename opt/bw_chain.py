#!/usr/bin/env python3
"""Fixed latency vs bandwidth for DEPENDENT chains of streaming-read dispatches: time per dispatch = a + S / BW."""
import time, numpy as np, mlx.core as mx
GB = 8
N = GB * (1 << 30) // 4
a = mx.random.randint(0, 1 << 30, (N // 1024, 1024)).astype(mx.uint32); mx.eval(a)
SRC = """
    constexpr uint CH = 16;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint sgid = thread_position_in_grid.x >> 5;
    const device uint4* p = (const device uint4*)a + size_t(off[0]) * 64 + size_t(sgid) * (32 * CH) + lane;
    uint4 s = uint4(0u);
    for (uint i = 0; i < CH; ++i) s += p[size_t(i) * 32];
    uint t = s.x + s.y + s.z + s.w + dep[0];
    t = simd_sum(t);
    if (lane == 0) out[sgid] = t;
"""
k = mx.fast.metal_kernel(name='bwc', input_names=['a', 'off', 'dep'], output_names=['out'], source=SRC)
def chain(size_mb, n, distinct=True, dependent=True):
    nsg = int(size_mb * (1 << 20)) // (512 * 16)          # simdgroups (8 KB each)
    dep = mx.zeros((4,), dtype=mx.uint32); outs = []
    step_kb = (size_mb * 1024) if distinct else 0
    for i in range(n):
        off = mx.array([int(i * step_kb) % (GB * 1024 * 1024 - int(size_mb * 1024) - 1024)], dtype=mx.uint32)   # in KiB units (x64 uint4 = 1 KiB)
        o = k(inputs=[a, off, dep], grid=(nsg * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(nsg,)], output_dtypes=[mx.uint32])[0]
        if dependent: dep = o
        else: outs.append(o)
    return [dep] if dependent else outs
for dependent in (True, False):
    for distinct in (True, False):
        for size_mb in (1, 4, 15, 60, 240):
            n = max(8, min(256, int(6000 // size_mb)))
            best = 1e9
            for rep in range(5):
                c = chain(size_mb, n, distinct, dependent); t = time.perf_counter(); mx.eval(*c); best = min(best, time.perf_counter() - t)
            per = best / n
            print(f'{"dependent" if dependent else "independent":11s} {"distinct" if distinct else "same    "} {size_mb:4d} MB x {n:3d}: {per*1e6:8.1f} us/dispatch  -> {size_mb*1.048576e-3/per:6.0f} GB/s', flush=True)
