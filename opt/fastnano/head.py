# SPDX-License-Identifier: Apache-2.0
"""Two-stage output head for samplers that only look at the top of the distribution (min-p, greedy).

The 262,144 x 3072 output head is 0.86 GB of 8-bit weights and is read in full for every token (1.7 ms at this
machine's memory bandwidth). A min-p sampler only ever uses tokens whose logit is within M = -ln(min_p) of the best one
(5.3 logits for min_p = 0.005; the median support is 4 tokens). So:

  1. screen : score every token with the high nibble of each weight (0.43 GB). Error vs the exact logit: std 0.18,
              largest seen in 1.8e8 samples 1.37.
  2. refine : every token whose screening score is within M + DELTA of the best screening score is recomputed from the
              full 8-bit row with the stock kernel's arithmetic. All other tokens keep the screening score, which is
              far below the min-p cut, so the sampler drops them exactly as it would have with exact logits.

A token of the true support is skipped only if two screening errors differ by more than DELTA (6 logits; one error has a
standard deviation of 0.18), so the sampled distribution is the stock one. The stock head stays in use for prompts, for
samplers that read the tail (plain temperature, top-p, top-k) and whenever logit processors are active.
"""
from functools import cache

import os

import mlx.core as mx

DELTA = 6.0
_PLANES = {}           # id(head) -> (hi_w, hi_s, hi_b)
_ORIG = {}
state = {"margin": None, "calls": 0}   # "margin" is a manual override for tests; runtime.py supplies the per-cycle value

_REFINE = """
    constexpr uint M = %(M)d;
    constexpr uint K = 3072;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint blk = thread_position_in_grid.x >> 5;
    const uint m = thread_position_in_grid.y;
    const uint vocab = uint(weight_shape[0]);
    const uint t0 = blk * 64 + lane * 2;
    const device float *pm = proxy + size_t(m) * vocab;
    float v0 = pm[t0];
    float v1 = pm[t0 + 1];
    const float th = thr[m];
    uint m0 = simd_or(v0 >= th ? (1u << lane) : 0u);
    uint m1 = simd_or(v1 >= th ? (1u << lane) : 0u);
    const device float4 *x4 = (const device float4 *)x;
    for (uint pass = 0; pass < 2; ++pass) {
        uint bits = pass == 0 ? m0 : m1;
        while (bits != 0u) {
            const uint owner = ctz(bits);
            bits &= bits - 1u;
            const size_t row = size_t(blk) * 64 + owner * 2 + pass;
            float acc = 0.0f;
#if %(M)d == 1
            // same arithmetic as ml5_affine_head_m1_u4
            const device uint4 *packed4 = (const device uint4 *)weight;
            for (uint p = lane; p < K / 16; p += 32) {
                const uint g = p >> 2;
                const uint xm = p * 4;
                float4 a0 = x4[xm + 0];
                float4 a1 = x4[xm + 1];
                float4 a2 = x4[xm + 2];
                float4 a3 = x4[xm + 3];
                float4 s = (a0 + a1) + (a2 + a3);
                float sx = (s.x + s.y) + (s.z + s.w);
                uint4 u = packed4[row * (K / 16) + p];
                float4 d0 = float4(as_type<uchar4>(u.x));
                float4 d1 = float4(as_type<uchar4>(u.y));
                float4 d2 = float4(as_type<uchar4>(u.z));
                float4 d3 = float4(as_type<uchar4>(u.w));
                float dp = (dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3));
                size_t sb = row * (K / 64) + g;
                acc = fma(float(scales[sb]), dp, fma(float(biases[sb]), sx, acc));
            }
#else
            // same arithmetic as ml5_affine_head_multi_u2
            const device uint2 *packed = (const device uint2 *)weight;
            for (uint p = lane; p < K / 8; p += 32) {
                const uint g = p >> 3;
                uint2 u = packed[row * (K / 8) + p];
                float4 d0 = float4(as_type<uchar4>(u.x));
                float4 d1 = float4(as_type<uchar4>(u.y));
                const uint xm = m * (K / 4) + p * 2;
                float4 a0 = x4[xm];
                float4 a1 = x4[xm + 1];
                float4 s = a0 + a1;
                float sx = (s.x + s.y) + (s.z + s.w);
                float dp = dot(a0, d0) + dot(a1, d1);
                size_t sb = row * (K / 64) + g;
                acc = fma(float(scales[sb]), dp, fma(float(biases[sb]), sx, acc));
            }
#endif
            const float val = simd_sum(acc);
            if (lane == owner) { if (pass == 0) v0 = val; else v1 = val; }
        }
    }
    device float *om = out + size_t(m) * vocab;
    om[t0] = v0;
    om[t0 + 1] = v1;
"""


@cache
def _refine_kernel(m):
    return mx.fast.metal_kernel(
        name=f"fn_head_refine_m{m}", input_names=["proxy", "thr", "x", "weight", "scales", "biases"],
        output_names=["out"], source=_REFINE % {"M": m},
    )


# Screening kernel. Plane layout: each uint32 holds 8 columns; the low nibbles of its 4 bytes are columns 0..3 and the
# high nibbles are columns 4..7, so two masks and two uchar4 -> float4 conversions unpack a word.
_SCREEN = """
    constexpr uint M = %(M)d;
    constexpr uint R = %(R)d;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(weight_shape[0]);
    if (base >= vocab) return;
    const device uint2 *packed2 = (const device uint2 *)weight;
    const device float4 *x4 = (const device float4 *)x;
    float acc[R][M] = {};
    for (uint p = lane; p < 192; p += 32) {
        const uint g = p >> 2;
        float4 a0[M], a1[M], a2[M], a3[M];
        float sx[M];
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            const uint xm = m * 768 + p * 4;
            a0[m] = x4[xm + 0]; a1[m] = x4[xm + 1]; a2[m] = x4[xm + 2]; a3[m] = x4[xm + 3];
            float4 s = (a0[m] + a1[m]) + (a2[m] + a3[m]);
            sx[m] = (s.x + s.y) + (s.z + s.w);
        }
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const size_t row = size_t(base + r);
            const uint2 u = packed2[row * 192 + p];
            const float4 d0 = float4(as_type<uchar4>(u.x & 0x0F0F0F0Fu));
            const float4 d1 = float4(as_type<uchar4>((u.x >> 4) & 0x0F0F0F0Fu));
            const float4 d2 = float4(as_type<uchar4>(u.y & 0x0F0F0F0Fu));
            const float4 d3 = float4(as_type<uchar4>((u.y >> 4) & 0x0F0F0F0Fu));
            const size_t sb = row * 48 + g;
            const float sc = float(scales[sb]);
            const float bi = float(biases[sb]);
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                const float dp = (dot(a0[m], d0) + dot(a1[m], d1)) + (dot(a2[m], d2) + dot(a3[m], d3));
                acc[r][m] = fma(sc, dp, fma(bi, sx[m], acc[r][m]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float val = simd_sum(acc[r][m]);
            if (lane == 0) out[size_t(m) * vocab + base + r] = val;
        }
    }
"""
SCREEN_R = {}                      # weight rows per simdgroup by number of input rows (default 2)
SCREEN_TG = 64


@cache
def _screen_kernel(m, r):
    return mx.fast.metal_kernel(
        name=f"fn_head_screen_m{m}_r{r}", input_names=["x", "weight", "scales", "biases"], output_names=["out"],
        source=_SCREEN % {"M": m, "R": r},
    )


def screen(x, hi_w, hi_s, hi_b, r=None, tg=None):
    rows, vocab = x.shape[1], hi_w.shape[0]
    r = r or SCREEN_R.get(rows, 2)
    tg = tg or SCREEN_TG
    grid_x = (((vocab // r) * 32 + tg - 1) // tg) * tg
    return _screen_kernel(rows, r)(
        inputs=[x, hi_w, hi_s, hi_b], grid=(grid_x, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(rows, vocab)], output_dtypes=[mx.float32],
    )[0]


def build_planes(head):
    """High-nibble plane of an affine 8-bit / group-64 head with matching scales and biases."""
    key = id(head)
    if key not in _PLANES:
        v = head.weight.shape[0]
        chunks = []
        for a in range(0, v, 32768):
            b8 = (head.weight[a:a + 32768].view(mx.uint8) >> 4).reshape(-1, 384, 2, 4)
            packed = (b8[:, :, 0, :] | (b8[:, :, 1, :] << 4)).reshape(-1, 1536).view(mx.uint32)
            mx.eval(packed)
            chunks.append(packed)
        hi_w = mx.concatenate(chunks, axis=0)
        s = head.scales.astype(mx.float32)
        hi_s = (s * 16.0).astype(mx.bfloat16)
        hi_b = (head.biases.astype(mx.float32) + 7.5 * s).astype(mx.bfloat16)
        mx.eval(hi_w, hi_s, hi_b)
        _PLANES[key] = (hi_w, hi_s, hi_b)
    return _PLANES[key]


def screened_logits(head, x, margin):
    """x: (1, rows, 3072) float32. Exact logits for every token within ``margin`` of the best screening score."""
    rows, vocab = x.shape[1], head.weight.shape[0]
    proxy = screen(x, *build_planes(head))
    thr = proxy.max(axis=-1) - margin
    out = _refine_kernel(rows)(
        inputs=[proxy, thr, x, head.weight, head.scales, head.biases],
        grid=(32 * (vocab // 64), rows, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, vocab)], output_dtypes=[mx.float32],
    )[0]
    return out.reshape(1, rows, vocab)


# The screen is ALU-bound from 5 rows on: a 6-row pass takes 22.5 ms screened vs 19.2 with the stock head, an 8-row pass 29.1
# vs 21.7 (rows_cost.py). MTP cycles have 2-4 rows; the longer passes are context-copy windows (8 or 16 rows).
MAX_ROWS = int(os.environ.get("FASTNANO_HEAD_ROWS", "4") or 4)


def _eligible_head(self, h):
    import mlx.nn as nn

    head = self.lm_head
    return (
        head is not None and not self.training and h.ndim == 3 and 1 <= h.shape[0] * h.shape[1] <= MAX_ROWS
        and h.shape[2] == 3072 and type(head) is nn.QuantizedLinear and head.mode == "affine" and head.bits == 8
        and head.group_size == 64 and head.weight.shape[0] % 64 == 0 and head.weight.shape[1] == 768
        and head.scales.dtype == mx.bfloat16 and "bias" not in head and self.unemb_logits_in_fp32
        and mx.default_device() == mx.gpu
    )


def _project_logits(self, h):
    margin = state["margin"]
    if margin is None:
        from . import runtime
        margin = runtime.current("margin")
    if margin is None or not _eligible_head(self, h):
        return _ORIG["project"](self, h)
    state["calls"] += 1
    x = h.astype(mx.float32).reshape(1, -1, 3072)
    return screened_logits(self.lm_head, x, margin).reshape(*h.shape[:2], -1)


def install(lm):
    from omlx.patches.mistral_large5 import language as L

    build_planes(lm.lm_head)
    if "project" not in _ORIG:
        _ORIG["project"] = L.LanguageModel._project_logits
        L.LanguageModel._project_logits = _project_logits


def set_margin(min_p=None):
    """min_p -> screen for that sampler; 1.0 -> greedy (argmax only); None -> stock head."""
    import math

    state["margin"] = None if min_p is None else (-math.log(min_p) + DELTA)
