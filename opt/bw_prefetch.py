#!/usr/bin/env python3
"""Does an independent prefetch (page touch / line touch / full read) issued alongside the previous dependent dispatch hide the
cold-read latency of the next dependent dispatch?"""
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
    uint t = s.x + s.y + s.z + s.w + dep[0] + (pf[0] & 0u);
    t = simd_sum(t);
    if (lane == 0) out[sgid] = t;
"""
# touch one uint every STRIDE bytes of the region
TOUCH = """
    constexpr uint STRIDE = %(STRIDE)d;          // bytes
    const uint tid = thread_position_in_grid.x;
    const device uint* p = (const device uint*)a + size_t(off[0]) * 256 + size_t(tid) * (STRIDE / 4);
    out[tid] = p[0];
"""
k = mx.fast.metal_kernel(name='bwp', input_names=['a', 'off', 'dep', 'pf'], output_names=['out'], source=SRC)
touch = {s: mx.fast.metal_kernel(name=f'touch{s}', input_names=['a', 'off'], output_names=['out'], source=TOUCH % {'STRIDE': s}) for s in (16384, 4096, 128)}
zero = mx.zeros((4,), dtype=mx.uint32)
def chain(size_mb, n, pf_kind):
    nsg = int(size_mb * (1 << 20)) // (512 * 16)
    dep = zero; offs = [mx.array([int(i * size_mb * 1024)], dtype=mx.uint32) for i in range(n + 1)]
    for i in range(n):
        if pf_kind is None: pf = zero
        else:
            nt = int(size_mb * (1 << 20)) // pf_kind
            pf = touch[pf_kind](inputs=[a, offs[i]], grid=(nt, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(nt,)], output_dtypes=[mx.uint32])[0]
        if i == 0: pf_cur = zero                       # region 0 has no earlier slot
        dep_new = k(inputs=[a, offs[i], dep, zero], grid=(nsg * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(nsg,)], output_dtypes=[mx.uint32])[0]
        dep = dep_new
    return dep
def chain_pf(size_mb, n, pf_kind):
    """order on the GPU: op_{i-1}, pf_i (no barrier between), barrier, op_i ..."""
    nsg = int(size_mb * (1 << 20)) // (512 * 16)
    dep = zero; offs = [mx.array([int(i * size_mb * 1024)], dtype=mx.uint32) for i in range(n)]
    for i in range(n):
        if pf_kind is None: pf = zero
        else:
            nt = int(size_mb * (1 << 20)) // pf_kind
            pf = touch[pf_kind](inputs=[a, offs[i]], grid=(nt, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(nt,)], output_dtypes=[mx.uint32])[0]
        dep = k(inputs=[a, offs[i], dep, pf], grid=(nsg * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(nsg,)], output_dtypes=[mx.uint32])[0]
    return dep
for size_mb in (1, 4, 15, 60):
    n = max(8, min(256, int(6000 // size_mb)))
    for pf_kind in (None, 16384, 4096, 128):
        best = 1e9
        for rep in range(5):
            c = chain_pf(size_mb, n, pf_kind); t = time.perf_counter(); mx.eval(c); best = min(best, time.perf_counter() - t)
        per = best / n
        print(f'{size_mb:4d} MB x {n:3d} prefetch {str(pf_kind):>5s}: {per*1e6:8.1f} us/dispatch', flush=True)
