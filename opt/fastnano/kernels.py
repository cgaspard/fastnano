# SPDX-License-Identifier: Apache-2.0
"""Metal kernels that exploit exact activation sparsity of the clamped squared-ReLU.

About 86% of a routed expert's 4096 hidden units are exactly zero for any given token (the pre-activation is <= 0).
A zero hidden unit contributes exactly nothing to the down projection, so its weight column need not be read.
The down-projection weights are kept in a second, column-major copy so the columns of the live units are contiguous.

  relu2_mask : up projection + clamped ReLU^2 (same arithmetic as oMLX's ml5_mxfp4_relu2_v2) + a 4096-bit live mask
  w2t_sparse : weighted sum over the 10 routed experts of  W2[:, live] @ h[live]   (column-major MXFP4)
"""
from functools import cache

import mlx.core as mx

_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline float e8m0_to_float(uint e) {
    return as_type<float>(e == 0u ? 0x00400000u : (e == 255u ? 0x7fc00000u : (e << 23)));
}

inline void acc8_fp4_f4(uint word, float4 lo, float4 hi, thread float4 &s) {
    uint u0 = word;
    ushort4 h0 = ushort4(
        ushort(((u0 & 0x0007u) << 9) | ((u0 & 0x0008u) << 12)),
        ushort(((u0 & 0x0070u) << 5) | ((u0 & 0x0080u) <<  8)),
        ushort(((u0 & 0x0700u) << 1) | ((u0 & 0x0800u) <<  4)),
        ushort(((u0 & 0x7000u) >> 3) |  (u0 & 0x8000u))
    );
    uint u1 = word >> 16;
    ushort4 h1 = ushort4(
        ushort(((u1 & 0x0007u) << 9) | ((u1 & 0x0008u) << 12)),
        ushort(((u1 & 0x0070u) << 5) | ((u1 & 0x0080u) <<  8)),
        ushort(((u1 & 0x0700u) << 1) | ((u1 & 0x0800u) <<  4)),
        ushort(((u1 & 0x7000u) >> 3) |  (u1 & 0x8000u))
    );
    s = fma(lo, float4(as_type<half4>(h0)), s);
    s = fma(hi, float4(as_type<half4>(h1)), s);
}

inline float dot32_fp4_f4(
    uint4 w,
    float4 a0, float4 a1, float4 a2, float4 a3,
    float4 a4, float4 a5, float4 a6, float4 a7
) {
    float4 s = float4(0.0f);
    acc8_fp4_f4(w.x, a0, a1, s);
    acc8_fp4_f4(w.y, a2, a3, s);
    acc8_fp4_f4(w.z, a4, a5, s);
    acc8_fp4_f4(w.w, a6, a7, s);
    return (s.x + s.y) + (s.z + s.w);
}

// 8 MXFP4 nibbles -> two float4 (value * 2^-14)
inline void fp4x8(uint word, thread float4 &lo, thread float4 &hi) {
    uint u0 = word;
    ushort4 h0 = ushort4(
        ushort(((u0 & 0x0007u) << 9) | ((u0 & 0x0008u) << 12)),
        ushort(((u0 & 0x0070u) << 5) | ((u0 & 0x0080u) <<  8)),
        ushort(((u0 & 0x0700u) << 1) | ((u0 & 0x0800u) <<  4)),
        ushort(((u0 & 0x7000u) >> 3) |  (u0 & 0x8000u))
    );
    uint u1 = word >> 16;
    ushort4 h1 = ushort4(
        ushort(((u1 & 0x0007u) << 9) | ((u1 & 0x0008u) << 12)),
        ushort(((u1 & 0x0070u) << 5) | ((u1 & 0x0080u) <<  8)),
        ushort(((u1 & 0x0700u) << 1) | ((u1 & 0x0800u) <<  4)),
        ushort(((u1 & 0x7000u) >> 3) |  (u1 & 0x8000u))
    );
    lo = float4(as_type<half4>(h0));
    hi = float4(as_type<half4>(h1));
}
"""

# Same arithmetic as oMLX's ml5_mxfp4_relu2_v2; additionally writes one 32-bit live mask per threadgroup (32 rows).
_RELU2_MASK = """
    constexpr uint NUM_SG = 4;
    constexpr uint R_PER_LG = 2;
    constexpr uint TGS = NUM_SG * 32;
    constexpr uint ROWS_PER_TG = NUM_SG * 4 * R_PER_LG;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;

    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint lg = lane >> 3;
    const uint rlane = lane & 7;

    const uint tok = slot / 10;
    const uint expert = uint(indices[slot]);

    threadgroup float4 x_sh[24][9];
    threadgroup uint bits_sh[16];
    const device bfloat4* x4 = (const device bfloat4*)(x + size_t(tok) * 768);
    for (uint idx4 = tid; idx4 < 192; idx4 += TGS) {
        x_sh[idx4 >> 3][idx4 & 7] = float4(x4[idx4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lrow = (sg * 4 + lg) * R_PER_LG;
    const uint row_base = tg_x * ROWS_PER_TG + lrow;
    const size_t exp_row_base = size_t(expert) * 4096 + row_base;
    const device uint4* w4 = (const device uint4*)weight;

    float acc[R_PER_LG];
    #pragma unroll
    for (uint r = 0; r < R_PER_LG; ++r) {
        acc[r] = 0.0f;
    }

    #pragma unroll
    for (uint gi = 0; gi < 3; ++gi) {
        const uint g = rlane + gi * 8;
        float4 a0 = x_sh[g][0];
        float4 a1 = x_sh[g][1];
        float4 a2 = x_sh[g][2];
        float4 a3 = x_sh[g][3];
        float4 a4 = x_sh[g][4];
        float4 a5 = x_sh[g][5];
        float4 a6 = x_sh[g][6];
        float4 a7 = x_sh[g][7];

        #pragma unroll
        for (uint r = 0; r < R_PER_LG; ++r) {
            const size_t idx = (exp_row_base + r) * 24 + g;
            const uint4 w = w4[idx];
            const float scale = e8m0_to_float(uint(scales[idx]));
            const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
            acc[r] = fma(dot * 16384.0f, scale, acc[r]);
        }
    }

    const float lim = limit[0];
    const float inv_lim = 1.0f / lim;
    const size_t out_base = size_t(slot) * 4096 + row_base;

    uint live = 0u;
    #pragma unroll
    for (uint r = 0; r < R_PER_LG; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (rlane == 0) {
            float z = float(bfloat(v));
            if (z > 0.0f) {
                z = float(bfloat(lim * tanh(z * inv_lim)));
                const bfloat o = bfloat(z * z);
                out[out_base + r] = o;
                if (float(o) != 0.0f) live |= (1u << r);
            } else {
                out[out_base + r] = bfloat(0.0f);
            }
        }
    }
    if (rlane == 0) {
        bits_sh[sg * 4 + lg] = live;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint m = 0u;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            m |= bits_sh[i] << (2 * i);
        }
        mask[size_t(slot) * 128 + tg_x] = m;
    }
"""

# relu2_mask with shared reads: tokens of one pass that route to the same expert are paired in order; the first of a
# pair reads the weights once and computes both tokens' rows (same arithmetic per token), the second returns at once.
# One thread per threadgroup finds the pairing, so the lookup costs nothing.
_RELU2_MASK_DD = """
    constexpr uint NUM_SG = 4;
    constexpr uint R_PER_LG = 2;
    constexpr uint TGS = NUM_SG * 32;
    constexpr uint ROWS_PER_TG = NUM_SG * 4 * R_PER_LG;
    constexpr uint NONE = 0xFFFFFFFFu;
    constexpr uint SKIP = 0xFFFFFFFEu;

    const uint tid = thread_position_in_threadgroup.x;
    const uint tg_x = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint nslots = nsl[0];

    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint lg = lane >> 3;
    const uint rlane = lane & 7;

    const uint tok = slot / 10;
    const uint expert = uint(indices[slot]);

    threadgroup uint partner_sh;
    threadgroup float4 x_sh[24][9];
    threadgroup bfloat4 xb_sh[24][8];
    threadgroup uint bits_sh[16];
    threadgroup uint bitsb_sh[16];
    if (tid == 0) {
        uint before = 0u;
        for (uint s = 0; s < tok * 10; ++s) {
            before += (uint(indices[s]) == expert) ? 1u : 0u;
        }
        uint p = NONE;
        if (before & 1u) {
            p = SKIP;                                  // the previous token with this expert computes this slot too
        } else {
            for (uint s = (tok + 1) * 10; s < nslots; ++s) {
                if (uint(indices[s]) == expert) { p = s; break; }
            }
        }
        partner_sh = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint partner = partner_sh;
    if (partner == SKIP) {
        return;
    }
    const bool two = partner != NONE;

    const device bfloat4* x4 = (const device bfloat4*)(x + size_t(tok) * 768);
    for (uint idx4 = tid; idx4 < 192; idx4 += TGS) {
        x_sh[idx4 >> 3][idx4 & 7] = float4(x4[idx4]);
    }
    if (two) {
        const device bfloat4* xb4 = (const device bfloat4*)(x + size_t(partner / 10) * 768);
        for (uint idx4 = tid; idx4 < 192; idx4 += TGS) {
            xb_sh[idx4 >> 3][idx4 & 7] = xb4[idx4];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lrow = (sg * 4 + lg) * R_PER_LG;
    const uint row_base = tg_x * ROWS_PER_TG + lrow;
    const size_t exp_row_base = size_t(expert) * 4096 + row_base;
    const device uint4* w4 = (const device uint4*)weight;

    float acc[R_PER_LG];
    float accb[R_PER_LG];
    #pragma unroll
    for (uint r = 0; r < R_PER_LG; ++r) {
        acc[r] = 0.0f;
        accb[r] = 0.0f;
    }

    #pragma unroll
    for (uint gi = 0; gi < 3; ++gi) {
        const uint g = rlane + gi * 8;
        float4 a0 = x_sh[g][0];
        float4 a1 = x_sh[g][1];
        float4 a2 = x_sh[g][2];
        float4 a3 = x_sh[g][3];
        float4 a4 = x_sh[g][4];
        float4 a5 = x_sh[g][5];
        float4 a6 = x_sh[g][6];
        float4 a7 = x_sh[g][7];
        if (two) {
            const float4 b0 = float4(xb_sh[g][0]);
            const float4 b1 = float4(xb_sh[g][1]);
            const float4 b2 = float4(xb_sh[g][2]);
            const float4 b3 = float4(xb_sh[g][3]);
            const float4 b4 = float4(xb_sh[g][4]);
            const float4 b5 = float4(xb_sh[g][5]);
            const float4 b6 = float4(xb_sh[g][6]);
            const float4 b7 = float4(xb_sh[g][7]);
            #pragma unroll
            for (uint r = 0; r < R_PER_LG; ++r) {
                const size_t idx = (exp_row_base + r) * 24 + g;
                const uint4 w = w4[idx];
                const float scale = e8m0_to_float(uint(scales[idx]));
                const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
                acc[r] = fma(dot * 16384.0f, scale, acc[r]);
                const float dotb = dot32_fp4_f4(w, b0, b1, b2, b3, b4, b5, b6, b7);
                accb[r] = fma(dotb * 16384.0f, scale, accb[r]);
            }
        } else {
            #pragma unroll
            for (uint r = 0; r < R_PER_LG; ++r) {
                const size_t idx = (exp_row_base + r) * 24 + g;
                const uint4 w = w4[idx];
                const float scale = e8m0_to_float(uint(scales[idx]));
                const float dot = dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
                acc[r] = fma(dot * 16384.0f, scale, acc[r]);
            }
        }
    }

    const float lim = limit[0];
    const float inv_lim = 1.0f / lim;
    const size_t out_base = size_t(slot) * 4096 + row_base;
    const size_t outb_base = size_t(two ? partner : slot) * 4096 + row_base;

    uint live = 0u;
    uint liveb = 0u;
    #pragma unroll
    for (uint r = 0; r < R_PER_LG; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        float vb = accb[r];
        vb += simd_shuffle_xor(vb, 4);
        vb += simd_shuffle_xor(vb, 2);
        vb += simd_shuffle_xor(vb, 1);
        if (rlane == 0) {
            float z = float(bfloat(v));
            if (z > 0.0f) {
                z = float(bfloat(lim * tanh(z * inv_lim)));
                const bfloat o = bfloat(z * z);
                out[out_base + r] = o;
                if (float(o) != 0.0f) live |= (1u << r);
            } else {
                out[out_base + r] = bfloat(0.0f);
            }
            if (two) {
                float zb = float(bfloat(vb));
                if (zb > 0.0f) {
                    zb = float(bfloat(lim * tanh(zb * inv_lim)));
                    const bfloat ob = bfloat(zb * zb);
                    out[outb_base + r] = ob;
                    if (float(ob) != 0.0f) liveb |= (1u << r);
                } else {
                    out[outb_base + r] = bfloat(0.0f);
                }
            }
        }
    }
    if (rlane == 0) {
        bits_sh[sg * 4 + lg] = live;
        bitsb_sh[sg * 4 + lg] = liveb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint m = 0u;
        uint mb = 0u;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            m |= bits_sh[i] << (2 * i);
            mb |= bitsb_sh[i] << (2 * i);
        }
        mask[size_t(slot) * 128 + tg_x] = m;
        if (two) {
            mask[size_t(partner) * 128 + tg_x] = mb;
        }
    }
"""

# Column-major sparse down projection, weighted sum over K experts.
#   wt     : uint32 [E, 4096, 96]   column j of expert e = 768 nibbles (row i at word i/8, bits 4*(i%8))
#   st     : uint8  [E, 128, 768]   block scales, block-major
#   h      : bfloat [slots, 4096], mask: uint32 [slots, 128]
# One threadgroup = 8 consecutive output rows of one token; 160 threads: simdgroup -> 2 experts, lane -> 4 blocks.
_W2T_SPARSE = """
    constexpr uint K_SG = 5;
    constexpr uint K_PER_SG = 2;

    const uint tid = thread_position_in_threadgroup.x;
    const uint chunk = threadgroup_position_in_grid.x;      // 0..95  -> output rows 8*chunk .. 8*chunk+7
    const uint tok = threadgroup_position_in_grid.y;

    const uint sg = tid >> 5;
    const uint lane = tid & 31;

    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);

    const size_t idx_tok_base = size_t(tok) * 10;
    const uint k_start = sg * K_PER_SG;
    const uint k_end = k_start + K_PER_SG;

    for (uint k = k_start; k < k_end; ++k) {
        const size_t slot = idx_tok_base + k;
        const uint expert = uint(indices[slot]);
        const float sc = float(scores[slot]) * 16384.0f;
        const device bfloat* hs = h + slot * 4096;
        const device uint* ms = mask + slot * 128;
        const device uint* wcol = wt + size_t(expert) * (4096 * 96) + chunk;
        const device uchar* srow = st + size_t(expert) * (128 * 768) + chunk * 8;

        #pragma unroll
        for (uint gi = 0; gi < 4; ++gi) {
            const uint b = lane + gi * 32;
            uint m = ms[b];
            if (m == 0u) continue;
            float4 p_lo = float4(0.0f);
            float4 p_hi = float4(0.0f);
            do {
                const uint bit = ctz(m);
                m &= (m - 1u);
                const uint j = b * 32 + bit;
                const float hj = float(hs[j]);
                float4 v_lo, v_hi;
                fp4x8(wcol[size_t(j) * 96], v_lo, v_hi);
                p_lo = fma(float4(hj), v_lo, p_lo);
                p_hi = fma(float4(hj), v_hi, p_hi);
            } while (m != 0u);
            const device uchar* sb = srow + size_t(b) * 768;
            const float4 s_lo = float4(e8m0_to_float(uint(sb[0])), e8m0_to_float(uint(sb[1])),
                                       e8m0_to_float(uint(sb[2])), e8m0_to_float(uint(sb[3])));
            const float4 s_hi = float4(e8m0_to_float(uint(sb[4])), e8m0_to_float(uint(sb[5])),
                                       e8m0_to_float(uint(sb[6])), e8m0_to_float(uint(sb[7])));
            acc_lo = fma(p_lo * s_lo, float4(sc), acc_lo);
            acc_hi = fma(p_hi * s_hi, float4(sc), acc_hi);
        }
    }

    threadgroup float sg_partial[K_SG][8];
    float r0 = simd_sum(acc_lo.x), r1 = simd_sum(acc_lo.y), r2 = simd_sum(acc_lo.z), r3 = simd_sum(acc_lo.w);
    float r4 = simd_sum(acc_hi.x), r5 = simd_sum(acc_hi.y), r6 = simd_sum(acc_hi.z), r7 = simd_sum(acc_hi.w);
    if (lane == 0) {
        sg_partial[sg][0] = r0; sg_partial[sg][1] = r1; sg_partial[sg][2] = r2; sg_partial[sg][3] = r3;
        sg_partial[sg][4] = r4; sg_partial[sg][5] = r5; sg_partial[sg][6] = r6; sg_partial[sg][7] = r7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane < 8) {
        float total = 0.0f;
        #pragma unroll
        for (uint s = 0; s < K_SG; ++s) {
            total += sg_partial[s][lane];
        }
        out[size_t(tok) * 768 + chunk * 8 + lane] = bfloat(total);
    }
"""


@cache
def _kernel(name, inputs, outputs, source):
    return mx.fast.metal_kernel(
        name=name, input_names=list(inputs), output_names=list(outputs), source=source,
        header=_HEADER, ensure_row_contiguous=True,
    )


def relu2_mask(x, weight, scales, indices, limit):
    """h = clamp_relu2(W1[idx] @ x) for the 10 routed experts of each token, plus the live-unit bit mask."""
    k = _kernel("fn_mxfp4_relu2_mask", ("x", "weight", "scales", "indices", "limit"), ("out", "mask"), _RELU2_MASK)
    slots = indices.size
    h, mask = k(
        inputs=[x, weight, scales, indices, mx.array([limit], dtype=mx.float32)],
        grid=((4096 // 32) * 128, slots, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(slots, 4096), (slots, 128)],
        output_dtypes=[mx.bfloat16, mx.uint32],
    )
    return h, mask


def relu2_mask_dd(x, weight, scales, indices, limit):
    """relu2_mask that reads an expert once for each pair of tokens routed to it."""
    k = _kernel(
        "fn_mxfp4_relu2_mask_dd", ("x", "weight", "scales", "indices", "limit", "nsl"), ("out", "mask"), _RELU2_MASK_DD
    )
    slots = indices.size
    h, mask = k(
        inputs=[x, weight, scales, indices, mx.array([limit], dtype=mx.float32), mx.array([slots], dtype=mx.uint32)],
        grid=((4096 // 32) * 128, slots, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(slots, 4096), (slots, 128)],
        output_dtypes=[mx.bfloat16, mx.uint32],
    )
    return h, mask


def w2t_sparse_weighted_sum(h, mask, wt, st, indices, scores):
    """sum_k score_k * W2[e_k][:, live] @ h_k[live]  ->  (b, t, 768) bfloat16."""
    b, t = indices.shape[:2]
    m = b * t
    k = _kernel("fn_mxfp4_w2t_sparse", ("h", "mask", "wt", "st", "indices", "scores"), ("out",), _W2T_SPARSE)
    return k(
        inputs=[h, mask, wt, st, indices, scores],
        grid=(96 * 160, m, 1),
        threadgroup=(160, 1, 1),
        output_shapes=[(b, t, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]


def transpose_mxfp4(weight, scales):
    """Row-major MXFP4 [E, rows, cols/8] uint32 + [E, rows, cols/32] uint8  ->  column-major [E, cols, rows/8] + [E, cols/32, rows]."""
    e, rows, words = weight.shape
    shifts = mx.arange(8, dtype=mx.uint32) * 4
    nib = ((weight[..., None] >> shifts) & 15).astype(mx.uint8).reshape(e, rows, words * 8)
    nib = nib.transpose(0, 2, 1).reshape(e, words * 8, rows // 8, 8).astype(mx.uint32)
    wt = mx.sum(nib << shifts, axis=-1).astype(mx.uint32)
    return wt, mx.contiguous(scales.transpose(0, 2, 1))


# ---------------------------------------------------------------------------------------------------------------------
# v2: one simdgroup reads whole columns contiguously (384 B per live column, 3 words per lane = 24 output rows per lane)
# and writes a score-weighted partial for its block range; a second tiny kernel sums the partials in a fixed order.
_W2T_SPARSE_V2 = """
    constexpr uint NB = %(NB)d;
    constexpr uint G = 128 / NB;
    const uint lane = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint expert = uint(indices[slot]);
    const float sc = float(scores[slot]) * 16384.0f;
    const device bfloat* hs = h + size_t(slot) * 4096;
    const device uint* ms = mask + size_t(slot) * 128 + grp * NB;
    const device uint* wcol = wt + size_t(expert) * (4096 * 96) + 3 * lane;
    const device uint* srow = (const device uint*)(st + size_t(expert) * (128 * 768) + 24 * lane);
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f), a4 = float4(0.0f), a5 = float4(0.0f);
    for (uint bi = 0; bi < NB; ++bi) {
        uint m = ms[bi];
        if (m == 0u) continue;
        const uint b = grp * NB + bi;
        float4 p0 = float4(0.0f), p1 = float4(0.0f), p2 = float4(0.0f), p3 = float4(0.0f), p4 = float4(0.0f), p5 = float4(0.0f);
        do {
            const uint bit = ctz(m);
            m &= (m - 1u);
            const uint j = b * 32 + bit;
            const float4 hj = float4(float(hs[j]));
            const device uint* w = wcol + size_t(j) * 96;
            float4 lo, hi;
            fp4x8(w[0], lo, hi); p0 = fma(hj, lo, p0); p1 = fma(hj, hi, p1);
            fp4x8(w[1], lo, hi); p2 = fma(hj, lo, p2); p3 = fma(hj, hi, p3);
            fp4x8(w[2], lo, hi); p4 = fma(hj, lo, p4); p5 = fma(hj, hi, p5);
        } while (m != 0u);
        const device uint* sb = srow + size_t(b) * 192;
        a0 = fma(p0, e8x4(sb[0]), a0); a1 = fma(p1, e8x4(sb[1]), a1); a2 = fma(p2, e8x4(sb[2]), a2);
        a3 = fma(p3, e8x4(sb[3]), a3); a4 = fma(p4, e8x4(sb[4]), a4); a5 = fma(p5, e8x4(sb[5]), a5);
    }
    device float4* o = (device float4*)(partial + (size_t(slot) * G + grp) * 768 + 24 * lane);
    o[0] = a0 * sc; o[1] = a1 * sc; o[2] = a2 * sc; o[3] = a3 * sc; o[4] = a4 * sc; o[5] = a5 * sc;
"""

_REDUCE_PARTIALS = """
    const uint r = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    const uint n = uint(count[0]);
    const device float* p = partial + size_t(tok) * n * 768 + r;
    float total = 0.0f;
    for (uint i = 0; i < n; ++i) {
        total += p[size_t(i) * 768];
    }
    out[size_t(tok) * 768 + r] = bfloat(total);
"""

_E8X4 = """
inline float4 e8x4(uint u) {
    const uint4 e = uint4(u, u >> 8, u >> 16, u >> 24) & uint4(255u);
    const uint4 bits = select(select(e << uint4(23u), uint4(0x7fc00000u), e == uint4(255u)), uint4(0x00400000u), e == uint4(0u));
    return as_type<float4>(bits);
}
"""


@cache
def _kernel2(name, inputs, outputs, source):
    return mx.fast.metal_kernel(
        name=name, input_names=list(inputs), output_names=list(outputs), source=source,
        header=_HEADER + _E8X4, ensure_row_contiguous=True,
    )


def w2t_sparse_v2(h, mask, wt, st, indices, scores, nb=4):
    b, t = indices.shape[:2]
    m = b * t
    g = 128 // nb
    k = _kernel2(f"fn_mxfp4_w2t_sparse_v2_nb{nb}", ("h", "mask", "wt", "st", "indices", "scores"), ("partial",),
                 _W2T_SPARSE_V2 % {"NB": nb})
    partial = k(
        inputs=[h, mask, wt, st, indices, scores],
        grid=(32 * g, m * 10, 1), threadgroup=(32, 1, 1),
        output_shapes=[(m * 10 * g, 768)], output_dtypes=[mx.float32],
    )[0]
    r = _kernel2("fn_reduce_partials", ("partial", "count"), ("out",), _REDUCE_PARTIALS)
    return r(
        inputs=[partial, mx.array([10 * g], dtype=mx.uint32)],
        grid=(768, m, 1), threadgroup=(256, 1, 1),
        output_shapes=[(b, t, 768)], output_dtypes=[mx.bfloat16],
    )[0]


# Streaming reduce: lane <-> one partial row (reads it contiguously), simd_sum across lanes, then across simdgroups.
_REDUCE_STREAM = """
    constexpr uint N = %(N)d;                 // partial rows per token
    constexpr uint NSG = (N + 31) / 32;
    constexpr uint RC = 64;                   // output rows per threadgroup
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint chunk = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    threadgroup float part[NSG][RC];
    const bool live = tid < N;
    const device float4* p = (const device float4*)(partial + (size_t(tok) * N + (live ? tid : 0u)) * 768 + chunk * RC);
    for (uint i = 0; i < RC / 4; ++i) {
        float4 v = live ? p[i] : float4(0.0f);
        float sx = simd_sum(v.x), sy = simd_sum(v.y), sz = simd_sum(v.z), sw = simd_sum(v.w);
        if (lane == 0) {
            part[sg][4 * i + 0] = sx; part[sg][4 * i + 1] = sy; part[sg][4 * i + 2] = sz; part[sg][4 * i + 3] = sw;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RC) {
        float total = 0.0f;
        for (uint s = 0; s < NSG; ++s) total += part[s][tid];
        out[size_t(tok) * 768 + chunk * RC + tid] = bfloat(total);
    }
"""


def reduce_stream(partial, m, n, shape):
    r = _kernel2(f"fn_reduce_stream_{n}", ("partial",), ("out",), _REDUCE_STREAM % {"N": n})
    threads = max(64, ((n + 31) // 32) * 32)
    return r(inputs=[partial], grid=(threads, 768 // 64, m), threadgroup=(threads, 1, 1),
             output_shapes=[shape], output_dtypes=[mx.bfloat16])[0]


def w2t_sparse_v3(h, mask, wt, st, indices, scores, nb=4):
    """Sparse column-major down projection (v2 kernel) + streaming reduce."""
    b, t = indices.shape[:2]
    m = b * t
    g = 128 // nb
    k = _kernel2(f"fn_mxfp4_w2t_sparse_v2_nb{nb}", ("h", "mask", "wt", "st", "indices", "scores"), ("partial",),
                 _W2T_SPARSE_V2 % {"NB": nb})
    partial = k(
        inputs=[h, mask, wt, st, indices, scores],
        grid=(32 * g, m * 10, 1), threadgroup=(32, 1, 1),
        output_shapes=[(m * 10 * g, 768)], output_dtypes=[mx.float32],
    )[0]
    return reduce_stream(partial, m, 10 * g, (b, t, 768))


# ---------------------------------------------------------------------------------------------------------------------
# Affine 8-bit (group 64) matrix x vector(s): y[q, o] = sum_g scale[o, g] * (W8[o, g, :] . x[q, g, :]) + bias[o, g] * sum(x[q, g, :])
# MLX's stock qmv loads weights one byte at a time; here every lane loads 16 bytes per step and the simdgroup streams a
# row contiguously (512 bytes per step).
_Q8_GEMV_A = """
    constexpr uint R = %(R)d;            // input vectors
    constexpr uint RPS = %(RPS)d;        // output rows per simdgroup
    constexpr uint IN = %(IN)d;
    constexpr uint OUT = %(OUT)d;
    constexpr uint G = IN / 64;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint row0 = (thread_position_in_grid.x >> 5) * RPS;
    const device uint4* wp = (const device uint4*)w + size_t(row0) * (IN / 16) + lane;
    const device bfloat16_t* sp = scales + size_t(row0) * G + (lane >> 2);
    const device bfloat16_t* bp = biases + size_t(row0) * G + (lane >> 2);
    const device float4* xp = (const device float4*)x + lane * 4;
    for (uint r = 0; r < RPS; ++r) {
        float acc[R];
        for (uint q = 0; q < R; ++q) acc[q] = 0.0f;
        for (uint i = 0; i < IN / 512; ++i) {
            const uint4 v = wp[i * 32];
            const float4 f0 = float4(as_type<uchar4>(v.x)), f1 = float4(as_type<uchar4>(v.y));
            const float4 f2 = float4(as_type<uchar4>(v.z)), f3 = float4(as_type<uchar4>(v.w));
            const float s = float(sp[i * 8]), b = float(bp[i * 8]);
            for (uint q = 0; q < R; ++q) {
                const device float4* xq = xp + q * (IN / 4) + i * 128;
                const float4 x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
                const float4 d4 = fma(f0, x0, fma(f1, x1, fma(f2, x2, f3 * x3)));
                const float4 s4 = (x0 + x1) + (x2 + x3);
                acc[q] += s * ((d4.x + d4.y) + (d4.z + d4.w)) + b * ((s4.x + s4.y) + (s4.z + s4.w));
            }
        }
        for (uint q = 0; q < R; ++q) {
            const float t = simd_sum(acc[q]);
            if (lane == 0) out[size_t(q) * OUT + row0 + r] = bfloat(t);
        }
        wp += IN / 16; sp += G; bp += G;
    }
"""

# Strip-major: the x strip is loaded once per step and reused for RPS rows (RPS parallel row streams).
_Q8_GEMV_B = """
    constexpr uint R = %(R)d;
    constexpr uint RPS = %(RPS)d;
    constexpr uint IN = %(IN)d;
    constexpr uint OUT = %(OUT)d;
    constexpr uint G = IN / 64;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint row0 = (thread_position_in_grid.x >> 5) * RPS;
    const device uint4* wp = (const device uint4*)w + size_t(row0) * (IN / 16) + lane;
    const device bfloat16_t* sp = scales + size_t(row0) * G + (lane >> 2);
    const device bfloat16_t* bp = biases + size_t(row0) * G + (lane >> 2);
    const device float4* xp = (const device float4*)x + lane * 4;
    float acc[RPS][R];
    for (uint r = 0; r < RPS; ++r) for (uint q = 0; q < R; ++q) acc[r][q] = 0.0f;
    for (uint i = 0; i < IN / 512; ++i) {
        float4 x0[R], x1[R], x2[R], x3[R]; float sx[R];
        for (uint q = 0; q < R; ++q) {
            const device float4* xq = xp + q * (IN / 4) + i * 128;
            x0[q] = xq[0]; x1[q] = xq[1]; x2[q] = xq[2]; x3[q] = xq[3];
            const float4 s4 = (x0[q] + x1[q]) + (x2[q] + x3[q]);
            sx[q] = (s4.x + s4.y) + (s4.z + s4.w);
        }
        for (uint r = 0; r < RPS; ++r) {
            const uint4 v = wp[size_t(r) * (IN / 16) + i * 32];
            const float4 f0 = float4(as_type<uchar4>(v.x)), f1 = float4(as_type<uchar4>(v.y));
            const float4 f2 = float4(as_type<uchar4>(v.z)), f3 = float4(as_type<uchar4>(v.w));
            const float s = float(sp[r * G + i * 8]), b = float(bp[r * G + i * 8]);
            for (uint q = 0; q < R; ++q) {
                const float4 d4 = fma(f0, x0[q], fma(f1, x1[q], fma(f2, x2[q], f3 * x3[q])));
                acc[r][q] += s * ((d4.x + d4.y) + (d4.z + d4.w)) + b * sx[q];
            }
        }
    }
    for (uint r = 0; r < RPS; ++r) for (uint q = 0; q < R; ++q) {
        const float t = simd_sum(acc[r][q]);
        if (lane == 0) out[size_t(q) * OUT + row0 + r] = bfloat(t);
    }
"""


def q8_gemv(x, w, scales, biases, variant="A", rps=2, tg=32):
    """x [..., R, IN] (any float dtype) times an affine-8/group-64 matrix [OUT, IN]; returns bf16 [..., R, OUT]."""
    lead = x.shape[:-2]
    r, n_in = x.shape[-2:]
    n_out = w.shape[0]
    assert n_in % 512 == 0 and n_out % rps == 0 and w.shape[1] * 4 == n_in
    src = (_Q8_GEMV_A if variant == "A" else _Q8_GEMV_B) % {"R": r, "RPS": rps, "IN": n_in, "OUT": n_out}
    k = _kernel2(f"fn_q8_gemv_{variant}_{r}_{rps}_{n_in}_{n_out}", ("x", "w", "scales", "biases"), ("out",), src)
    xf = x.reshape(r, n_in).astype(mx.float32)
    out = k(inputs=[xf, w, scales, biases], grid=(32 * (n_out // rps), 1, 1), threadgroup=(tg, 1, 1),
            output_shapes=[(r, n_out)], output_dtypes=[mx.bfloat16])[0]
    return out.reshape(*lead, r, n_out)
