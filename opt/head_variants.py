#!/usr/bin/env python3
"""Output head (262144 x 3072, 8-bit affine g64): rows-per-simdgroup / threadgroup variants of the 1-row kernel."""
import sys, time, numpy as np, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5.kernels import affine_decode_head
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
head = lm.lm_head; V = head.weight.shape[0]
H = np.load('val/head_hidden.npy')
SRC = """
    constexpr uint R = %(R)d;
    constexpr uint P_END = 192;
    constexpr uint N_GRP = 48;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;
    const device uint4 *packed4 = (const device uint4 *)weight;
    const device float4 *x4 = (const device float4 *)x;
    float acc[R] = {};
    for (uint p = lane; p < P_END; p += 32) {
        const uint g = p >> 2;
        uint xm = p * 4;
        float4 a0 = x4[xm + 0];
        float4 a1 = x4[xm + 1];
        float4 a2 = x4[xm + 2];
        float4 a3 = x4[xm + 3];
        float4 s = (a0 + a1) + (a2 + a3);
        float sx = (s.x + s.y) + (s.z + s.w);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            size_t row = size_t(base + r);
            uint4 u = packed4[row * P_END + p];
            float4 d0 = float4(as_type<uchar4>(u.x));
            float4 d1 = float4(as_type<uchar4>(u.y));
            float4 d2 = float4(as_type<uchar4>(u.z));
            float4 d3 = float4(as_type<uchar4>(u.w));
            float dp = (dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3));
            size_t sb = row * N_GRP + g;
            acc[r] = fma(float(scales[sb]), dp, fma(float(biases[sb]), sx, acc[r]));
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        float val = simd_sum(acc[r]);
        if (lane == 0) out[base + r] = val;
    }
"""
def make(R, tg):
    k = mx.fast.metal_kernel(name=f'head_r{R}_tg{tg}', input_names=['x', 'weight', 'scales', 'biases'], output_names=['out'], source=SRC % {'R': R})
    grid_x = (((V // R) * 32 + tg - 1) // tg) * tg
    return lambda x: k(inputs=[x, head.weight, head.scales, head.biases], grid=(grid_x, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(1, 1, V)], output_dtypes=[mx.float32])[0]
xs = [mx.array(H[i:i+1])[None] for i in range(0, 64, 8)]; mx.eval(xs)
def bench(fn, n=12):
    def run(): mx.eval([fn(x) for x in xs])
    for _ in range(3): run()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); run(); ts.append(time.perf_counter() - t)
    return (np.percentile(ts, 25) - 0.0003) / len(xs) * 1e3
ref = lambda x: affine_decode_head(x, head.weight, head.scales, head.biases)
r0 = np.array(ref(xs[0]))
print(f'reference kernel: {bench(ref):.3f} ms per head  ({0.856/bench(ref)*1e3:.0f} GB/s)')
for R in (1, 2, 4, 8, 16):
    for tg in (32, 64, 128, 256, 512):
        f = make(R, tg); o = np.array(f(xs[0])); ms = bench(f)
        print(f'R={R:2d} tg={tg:4d}: {ms:.3f} ms  ({0.856/ms*1e3:.0f} GB/s)  maxdiff vs ref {np.abs(o - r0).max():.2e}', flush=True)
