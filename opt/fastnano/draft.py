# SPDX-License-Identifier: Apache-2.0
"""Cheap draft head for the MTP proposal.

Speculative sampling is exact for ANY proposal distribution q, so the draft head does not have to score the whole
vocabulary. oMLX scores all 262,144 tokens with a 4-bit copy of the head (0.43 GB, ~0.9 ms per drafted token). Here:

  1. a 1-bit plane (sign of each weight around its group mean, 4 amplitude groups per row, 0.1 GB) gives a rough score
     for every token; only the best score of each block of 64 consecutive token ids is kept;
  2. the 64 blocks with the best maxima (4096 tokens; the cut comes from topk.select_blocks) are rescored from the exact 8-bit rows; every other token gets
     -inf, so q is the exact head's distribution restricted to those candidates.

On real hidden states the candidates always contained the exact top token and the min-p distributions overlap 99.8%.
"""
import os
import threading
from functools import cache

import mlx.core as mx

from . import topk as TK

BLOCK = 64
NSEL = 64
PARTS = 8          # refine: simdgroups per block (83 -> 31 us for 64 selected blocks, same logits bit for bit)
CPARTS = 8         # compact refine: simdgroups per selected block
POP_NP = 11        # popcount screen: bits of x in offset binary (range -128 .. +127.9 at POP_STEP; |x| peaks near 136)
POP_STEP = 0.125   # quantization step of x in the screen only (median |x| is 1.2); the refine reads the unquantized x
_PLANES = {}       # id(head) -> (bits [V, 96] uint32, params [V, 8] float32)
_ORIG = {}
_pending = threading.local()   # .cand = (ids, vals) of the last screened projection, for the draw that follows it
state = {"enabled": None, "calls": 0, "topk": os.environ.get("FASTNANO_TOPK", "1") != "0", "pop": os.environ.get("FASTNANO_POP", "1") != "0",
         "compact": os.environ.get("FASTNANO_COMPACT", "1") != "0"}   # True/False = manual override for tests; None = runtime.py decides per cycle

_SIGN_BLOCKMAX = """
    constexpr uint BLK = %(BLOCK)d;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint blk = thread_position_in_grid.x >> 5;
    const device float4 *x4 = (const device float4 *)x + lane * 24;
    float4 hv[24];
    float4 s4 = float4(0.0f);
    for (uint k = 0; k < 24; ++k) { hv[k] = x4[k]; s4 += hv[k]; }
    const float sh = (s4.x + s4.y) + (s4.z + s4.w);
    const uint grp = lane >> 3;
    const device uint *wp = bits + size_t(blk) * (BLK * 96) + lane * 3;
    const device float *pp = params + size_t(blk) * (BLK * 8);
    float best = -INFINITY;
    for (uint r = 0; r < BLK; ++r) {
        float4 accv = float4(0.0f);
        #pragma unroll
        for (uint k = 0; k < 3; ++k) {
            const uint w = wp[k];
            #pragma unroll
            for (uint q = 0; q < 8; ++q) {
                const bool4 sel = (uint4(w >> (4 * q)) & uint4(1u, 2u, 4u, 8u)) != uint4(0u);
                accv += select(float4(0.0f), hv[k * 8 + q], sel);
            }
        }
        const float b = (accv.x + accv.y) + (accv.z + accv.w);
        const float val = simd_sum(pp[grp] * sh + pp[4 + grp] * b);
        best = max(best, val);
        wp += 96;
        pp += 8;
    }
    if (lane == 0) out[blk] = best;
"""

# The same screen in integer arithmetic. The float kernel above is ALU-bound (301 us for a 101 MB plane; a kernel that
# only reads the plane takes 225 us). With x quantized to u = round(x / POP_STEP) + 2^(NP-1) (offset binary, NP bits),
# sum(x[bit]) = POP_STEP * (sum_b 2^b popcount(w & U_b) - 2^(NP-1) * popcount(w)): NP + 1 popcounts per 32 weights
# instead of 32 select+add. (Separate planes for positive and negative x need 2 * NP popcounts and are ALU-bound again
# from 9 magnitude bits on.) _XPLANES builds the planes of one x (one simdgroup per 32 columns, lane = bit) and also
# hands out the float32 copy of x and the per-word sums of the unquantized x for the group-mean term.
_XPLANES = """
    constexpr uint NP = %(NP)d;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint col = thread_position_in_grid.x;
    const uint word = col >> 5;
    const float v = float(h[col]);
    x32[col] = v;
    const uint m = uint(clamp(rint(v * %(INV)s) + float(1u << (NP - 1)), 0.0f, float((1u << NP) - 1u)));
    for (uint b = 0; b < NP; ++b) {
        const uint pw = simd_or(((m >> b) & 1u) << lane);
        if (lane == 0) planes[b * 96 + word] = pw;
    }
    const float ws = simd_sum(v);
    if (lane == 0) wsum[word] = ws;
"""

_SIGN_BLOCKMAX_POP = """
    constexpr uint BLK = %(BLOCK)d;
    constexpr uint NP = %(NP)d;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint blk = thread_position_in_grid.x >> 5;
    const uint grp = lane >> 3;
    uint3 pl[NP];
    for (uint b = 0; b < NP; ++b) {
        const device uint *q = planes + b * 96 + lane * 3;
        pl[b] = uint3(q[0], q[1], q[2]);
    }
    const float sh = (wsum[lane * 3] + wsum[lane * 3 + 1]) + wsum[lane * 3 + 2];
    const device uint *wp = bits + size_t(blk) * (BLK * 96) + lane * 3;
    const device float *pp = params + size_t(blk) * (BLK * 8);
    float best = -INFINITY;
    for (uint r = 0; r < BLK; ++r) {
        const uint3 w = uint3(wp[0], wp[1], wp[2]);
        int3 acc = -(int3(popcount(w)) << (NP - 1));
        #pragma unroll
        for (uint b = 0; b < NP; ++b) acc += int3(popcount(w & pl[b])) << b;
        const float bsum = %(STEP)s * float(acc.x + acc.y + acc.z);
        const float val = simd_sum(pp[grp] * sh + pp[4 + grp] * bsum);
        best = max(best, val);
        wp += 96;
        pp += 8;
    }
    if (lane == 0) out[blk] = best;
"""

# Exact rows (same arithmetic as ml5_affine_head_m1_u4) for the selected blocks, -inf for the rest.
_REFINE_BLOCKS = """
    constexpr uint BLK = %(BLOCK)d;
    constexpr uint PARTS = %(PARTS)d;              // simdgroups per block: the 64 rows of a selected block are latency-bound in one
    constexpr uint RPP = BLK / PARTS;
    constexpr uint K = 3072;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint sub = thread_position_in_grid.x >> 5;
    const uint blk = sub / PARTS;
    const uint part = sub %% PARTS;
    device float *o = out + size_t(blk) * BLK + part * RPP;
    if (bm[blk] < theta[0]) {
        for (uint i = lane; i < RPP; i += 32) o[i] = -INFINITY;
        return;
    }
    const device uint4 *packed4 = (const device uint4 *)weight;
    const device float4 *x4 = (const device float4 *)x;
    for (uint rr = 0; rr < RPP; rr += 2) {
        const size_t base = size_t(blk) * BLK + part * RPP + rr;
        float acc[2] = {};
        for (uint p = lane; p < K / 16; p += 32) {
            const uint g = p >> 2;
            const uint xm = p * 4;
            float4 a0 = x4[xm + 0];
            float4 a1 = x4[xm + 1];
            float4 a2 = x4[xm + 2];
            float4 a3 = x4[xm + 3];
            float4 s = (a0 + a1) + (a2 + a3);
            float sx = (s.x + s.y) + (s.z + s.w);
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                size_t row = base + r;
                uint4 u = packed4[row * (K / 16) + p];
                float4 d0 = float4(as_type<uchar4>(u.x));
                float4 d1 = float4(as_type<uchar4>(u.y));
                float4 d2 = float4(as_type<uchar4>(u.z));
                float4 d3 = float4(as_type<uchar4>(u.w));
                float dp = (dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3));
                size_t sb = row * (K / 64) + g;
                acc[r] = fma(float(scales[sb]), dp, fma(float(biases[sb]), sx, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const float val = simd_sum(acc[r]);
            if (lane == 0) o[rr + r] = val;
        }
    }
"""


@cache
def _kernels(block, nsel):
    k1 = mx.fast.metal_kernel(name=f"fn_sign_blockmax_{block}", input_names=["x", "bits", "params"], output_names=["out"],
                              source=_SIGN_BLOCKMAX % {"BLOCK": block})
    k3 = mx.fast.metal_kernel(name=f"fn_refine_blocks_{block}_p{PARTS}", input_names=["bm", "theta", "x", "weight", "scales", "biases"],
                              output_names=["out"], source=_REFINE_BLOCKS % {"BLOCK": block, "PARTS": PARTS})
    return k1, k3


# Compact tail of the draft head: the exact rows of the 64 selected blocks go into a 64 x 64 table instead of a dense
# vocabulary vector, the 64 best of those 4096 candidates are ranked directly, and the draw works on them. The dense
# route writes 1 MB of -inf, takes a log-softmax over the vocabulary and searches it again for its top 64. The
# candidates, their order and (up to rounding of the dropped normalization constant) their probabilities are the same.
_REFINE_COMPACT = """
    constexpr uint BLK = %(BLOCK)d;
    constexpr uint PARTS = %(PARTS)d;
    constexpr uint RPP = BLK / PARTS;
    constexpr uint K = 3072;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint sub = thread_position_in_grid.x >> 5;
    const uint slot = sub / PARTS;
    const uint part = sub %% PARTS;
    const uint blk = sel[slot];
    device float *o = out + size_t(slot) * BLK + part * RPP;
    const device uint4 *packed4 = (const device uint4 *)weight;
    const device float4 *x4 = (const device float4 *)x;
    for (uint rr = 0; rr < RPP; rr += 2) {
        const size_t base = size_t(blk) * BLK + part * RPP + rr;
        float acc[2] = {};
        for (uint p = lane; p < K / 16; p += 32) {
            const uint g = p >> 2;
            const uint xm = p * 4;
            float4 a0 = x4[xm + 0];
            float4 a1 = x4[xm + 1];
            float4 a2 = x4[xm + 2];
            float4 a3 = x4[xm + 3];
            float4 s = (a0 + a1) + (a2 + a3);
            float sx = (s.x + s.y) + (s.z + s.w);
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                size_t row = base + r;
                uint4 u = packed4[row * (K / 16) + p];
                float4 d0 = float4(as_type<uchar4>(u.x));
                float4 d1 = float4(as_type<uchar4>(u.y));
                float4 d2 = float4(as_type<uchar4>(u.z));
                float4 d3 = float4(as_type<uchar4>(u.w));
                float dp = (dot(a0, d0) + dot(a1, d1)) + (dot(a2, d2) + dot(a3, d3));
                size_t sb = row * (K / 64) + g;
                acc[r] = fma(float(scales[sb]), dp, fma(float(biases[sb]), sx, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const float val = simd_sum(acc[r]);
            if (lane == 0) o[rr + r] = val;
        }
    }
"""

# Rank of every candidate among the 4096 (descending logit, lower token id first on ties); the 64 best are written
# in order. One simdgroup per candidate; half of the table is enough to rule out most of them.
_TOP_COMPACT = """
    constexpr uint NSEL = %(NSEL)d;
    constexpr uint BLK = %(BLOCK)d;
    constexpr uint KOUT = 64;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint c = thread_position_in_grid.x >> 5;
    const uint id = sel[c / BLK] * BLK + (c %% BLK);
    const float v = cl[c];
    uint cnt = 0u;
    for (uint hf = 0; hf < 2; ++hf) {
        const uint bb = hf * (NSEL / 2) + lane * (NSEL / 64);
        for (uint b = bb; b < bb + NSEL / 64; ++b) {
            const uint base = sel[b] * BLK;
            const device float *q = cl + b * BLK;
            for (uint t = 0; t < BLK; ++t) {
                const float u = q[t];
                cnt += (u > v || (u == v && (base + t) < id)) ? 1u : 0u;
            }
        }
        if (hf == 0 && simd_sum(cnt) >= KOUT) return;
    }
    const uint rank = simd_sum(cnt);
    if (lane == 0 && rank < KOUT) {
        ids[rank] = int(id);
        vals[rank] = v;
    }
"""


@cache
def _compact_kernels(block, nsel, parts):
    kr = mx.fast.metal_kernel(name=f"fn_refine_compact_{block}_p{parts}", input_names=["sel", "x", "weight", "scales", "biases"],
                              output_names=["out"], source=_REFINE_COMPACT % {"BLOCK": block, "PARTS": parts})
    kt = mx.fast.metal_kernel(name=f"fn_top_compact_{block}_{nsel}", input_names=["cl", "sel"], output_names=["ids", "vals"],
                              source=_TOP_COMPACT % {"BLOCK": block, "NSEL": nsel})
    return kr, kt


def top_candidates(head, h, full=False):
    """h: (3072,) -> ids (1, 64) int32 and exact logits (1, 64) float32 of the 64 best of the 4096 screened candidates,
    in descending order (lower id first on ties): what topk.top64 finds in draft_logits(head, h). With full=True also
    the selected blocks (1, 64) and the 64 x 64 table of their exact logits."""
    bm, x = screen(head, h)
    sel = TK.select_blocks(bm)[0]
    kr, kt = _compact_kernels(BLOCK, NSEL, CPARTS)
    cl = kr(inputs=[sel, x, head.weight, head.scales, head.biases], grid=(32 * NSEL * CPARTS, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(NSEL * BLOCK,)], output_dtypes=[mx.float32])[0]
    ids, vals = kt(inputs=[cl, sel], grid=(32 * NSEL * BLOCK, 1, 1), threadgroup=(32, 1, 1),
                   output_shapes=[(1, 64), (1, 64)], output_dtypes=[mx.int32, mx.float32])
    return (ids, vals, sel, cl) if full else (ids, vals)


def take_candidates():
    """The candidates of the projection that came just before (once), or None."""
    cand = getattr(_pending, "cand", None)
    _pending.cand = None
    return cand


def drop_candidates():
    _pending.cand = None


@cache
def _draw(min_p, temp):
    import math

    def draw(ids, vals):
        drop = vals < vals[..., :1] + math.log(min_p)                # min-p relative to the best candidate
        scaled = mx.where(drop, -float("inf"), vals) * (1.0 / temp)
        logq = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
        pick = mx.random.categorical(logq)
        return mx.take_along_axis(ids, pick[:, None], axis=-1).reshape(-1), ids.reshape(-1), logq

    return mx.compile(draw, inputs=[mx.random.state], outputs=[mx.random.state])


def compact_ok(head) -> bool:
    return state.get("topk", True) and NSEL == TK.K == 64 and BLOCK == 64 and head.weight.shape[0] % (32 * TK.GROUP * BLOCK) == 0


def draw(head, h, min_p, temp):
    """One draft token and its proposal: token (1,), candidate ids (64,) int32, log q (1, 64) float32 (-inf = dropped).
    The same distribution minp._sample_draft_sparse builds from draft_logits, without the dense detour."""
    ids, vals = top_candidates(head, h)
    return _draw(float(min_p), float(temp))(ids, vals)


@cache
def _pop_kernels(block, np_, step):
    kx = mx.fast.metal_kernel(name=f"fn_xplanes_ob_{np_}", input_names=["h"], output_names=["planes", "wsum", "x32"],
                              source=_XPLANES % {"NP": np_, "INV": repr(float(1.0 / step)) + "f"})
    kp = mx.fast.metal_kernel(name=f"fn_sign_blockmax_popob_{block}_{np_}", input_names=["planes", "wsum", "bits", "params"],
                              output_names=["out"], source=_SIGN_BLOCKMAX_POP % {"BLOCK": block, "NP": np_, "STEP": repr(float(step)) + "f"})
    return kx, kp


def screen(head, h):
    """h: (3072,) of any float dtype -> (block maxima (1, nblk), x as float32 (3072,))."""
    nblk = head.weight.shape[0] // BLOCK
    bits, params = build_planes(head)
    if state.get("pop", True):
        kx, kp = _pop_kernels(BLOCK, POP_NP, POP_STEP)
        planes, wsum, x = kx(inputs=[h], grid=(3072, 1, 1), threadgroup=(32, 1, 1),
                             output_shapes=[(POP_NP * 96,), (96,), (3072,)], output_dtypes=[mx.uint32, mx.float32, mx.float32])
        bm = kp(inputs=[planes, wsum, bits, params], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(1, nblk)], output_dtypes=[mx.float32])[0]
        return bm, x
    x = h.astype(mx.float32)
    k1, _ = _kernels(BLOCK, NSEL)
    bm = k1(inputs=[x, bits, params], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(1, nblk)], output_dtypes=[mx.float32])[0]
    return bm, x


def build_planes(head):
    """Sign plane: bit = weight >= mean of its amplitude group (4 groups of 768 columns per row); the row score is
    sum_G (mu_G - alpha_G) * sum(x_G) + 2 * alpha_G * sum(x_G[bit]) with alpha_G = mean |w - mu_G|."""
    key = id(head)
    if key not in _PLANES:
        v = head.weight.shape[0]
        pow2 = mx.array([1 << i for i in range(32)], dtype=mx.uint32)
        bits, params = [], []
        for a in range(0, v, 16384):
            w = mx.dequantize(head.weight[a:a + 16384], head.scales[a:a + 16384], head.biases[a:a + 16384],
                              group_size=64, bits=8, mode="affine").astype(mx.float32).reshape(-1, 4, 768)
            mu = w.mean(axis=-1, keepdims=True)
            d = w - mu
            alpha = mx.abs(d).mean(axis=-1, keepdims=True)
            b = mx.where(d >= 0, pow2[None, None, :], mx.zeros((), dtype=mx.uint32)) if False else None
            bb = (d >= 0).reshape(-1, 96, 32)
            packed = mx.sum(mx.where(bb, pow2, mx.zeros((), dtype=mx.uint32)), axis=-1).astype(mx.uint32)
            par = mx.concatenate([(mu - alpha).reshape(-1, 4), (2.0 * alpha).reshape(-1, 4)], axis=-1)
            mx.eval(packed, par)
            bits.append(packed)
            params.append(par)
        _PLANES[key] = (mx.concatenate(bits, axis=0), mx.concatenate(params, axis=0))
        mx.eval(*_PLANES[key])
    return _PLANES[key]


def draft_logits(head, x):
    """x: (3072,) of any float dtype -> (V,) float32 logits, exact on the 4096 best-screened tokens and -inf elsewhere."""
    vocab = head.weight.shape[0]
    nblk = vocab // BLOCK
    bits, params = build_planes(head)
    from omlx.utils.sampling import fused_topk_logprobs

    k1, k3 = _kernels(BLOCK, NSEL)
    bm, x = screen(head, x)
    if state.get("topk", True) and NSEL == TK.K and TK.eligible_blocks(bm):
        theta = TK.select_blocks(bm)[1]                                             # NSEL-th best block maximum
    else:
        theta = fused_topk_logprobs(bm, NSEL, normalize=False)[1][0, NSEL - 1:]
    return k3(inputs=[bm, theta, x, head.weight, head.scales, head.biases], grid=(32 * nblk * PARTS, 1, 1), threadgroup=(32, 1, 1),
              output_shapes=[(vocab,)], output_dtypes=[mx.float32])[0]


def _eligible(self, h):
    import mlx.nn as nn

    head = self.lm_head
    enabled = state["enabled"]
    if enabled is None:
        from . import runtime
        enabled = runtime.current("draft", False)
    return (
        enabled and head is not None and not self.training and h.ndim == 3 and h.shape[0] * h.shape[1] == 1
        and h.shape[2] == 3072 and type(head) is nn.QuantizedLinear and head.mode == "affine" and head.bits == 8
        and head.group_size == 64 and head.weight.shape[0] % (BLOCK * 32) == 0 and head.weight.shape[1] == 768
        and head.scales.dtype == mx.bfloat16 and "bias" not in head and mx.default_device() == mx.gpu
    )


def _project_mtp_draft_logits(self, h):
    _pending.cand = None
    if not _eligible(self, h):
        return _ORIG["project"](self, h)
    state["calls"] += 1
    head = self.lm_head
    from . import minp

    if state["compact"] and compact_ok(head) and getattr(minp._local, "draft", False):
        # Inside the loop's draft chain the projection is followed by the draw from it (minp._sample_draft_sparse): hand
        # that draw the 64 candidates directly. The dense logits stay a lazy graph over the same 4096 exact values for
        # whoever else asks; nothing in the chain evaluates them.
        ids, vals, sel, cl = top_candidates(head, h.reshape(3072), full=True)
        _pending.cand = (ids, vals)
        vocab = int(head.weight.shape[0])
        tok = (sel.reshape(-1, 1).astype(mx.int32) * BLOCK + mx.arange(BLOCK, dtype=mx.int32)).reshape(-1)
        dense = mx.put_along_axis(mx.full((vocab,), -float("inf"), dtype=mx.float32), tok, cl, axis=0)
        return dense.reshape(1, 1, -1)
    return draft_logits(head, h.reshape(3072)).reshape(1, 1, -1)


def install(lm):
    from omlx.patches.mistral_large5 import language as L

    build_planes(lm.lm_head)
    if "project" not in _ORIG:
        _ORIG["project"] = L.LanguageModel._project_mtp_draft_logits
        L.LanguageModel._project_mtp_draft_logits = _project_mtp_draft_logits
