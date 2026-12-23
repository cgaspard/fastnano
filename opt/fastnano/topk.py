# SPDX-License-Identifier: Apache-2.0
"""The 64 largest of a 262,144-entry float32 row in three short, wide GPU kernels.

oMLX's fused top-k costs ~115-125 us on this shape (~90 us on 4,096 values) however few rows it gets: it extracts one
winner per round, 64 block rounds and 64 token rounds, each a simdgroup reduction plus a threadgroup barrier inside a
single 256-thread threadgroup, so the GPU sits almost idle while it runs. The same selection is done here by counting:

  block_max : maximum of every block of 64 tokens (4,096 per row) and of every group of 16 blocks (256 per row)
  select    : a block is out if 64 group maxima beat it; a survivor's rank among all block maxima is counted by one
              simdgroup -> the 64 best blocks (written at their rank) and the 64th best maximum `thr`
  top64     : a token of a selected block that is >= thr counts its rank among the 4,096 tokens of those blocks;
              rank < 64 writes (id, value) at position `rank`

Order and ties are oMLX's: descending value, lower index first, at both levels. The 64 largest tokens of a row always lie
in the 64 best blocks under that order and are all >= thr, so the result is identical (see test_topk.py). NaNs are read
as -inf so that the order is total and every output slot is written.
"""
from functools import cache

import mlx.core as mx

K = 64
BLOCK = 64
GROUP = 16

_SAN = """
inline float fn_san(float x) {
    return ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) ? -INFINITY : x;
}
"""

_BLOCK_MAX = """
    constexpr uint BLK = %(BLOCK)d;
    constexpr uint GRP = %(GROUP)d;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint grp = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint v = uint(lp_shape[1]);
    const uint nb = v / BLK;
    const uint blk = grp * GRP + sg;
    threadgroup float tg_m[GRP];
    const device float* p = lp + size_t(row) * v + size_t(blk) * BLK + lane * (BLK / 32);
    float m = fn_san(p[0]);
    for (uint i = 1; i < BLK / 32; ++i) m = max(m, fn_san(p[i]));
    m = simd_max(m);
    if (lane == 0) {
        bm[size_t(row) * nb + blk] = m;
        tg_m[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float g = (lane < GRP) ? tg_m[lane] : -INFINITY;
        g = simd_max(g);
        if (lane == 0) gm[size_t(row) * (nb / GRP) + grp] = g;
    }
"""

_GROUP_MAX = """
    constexpr uint GRP = %(GROUP)d;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint grp = thread_position_in_grid.x >> 5;
    const uint row = thread_position_in_grid.y;
    const uint nb = uint(bm_shape[1]);
    float g = (lane < GRP) ? fn_san(bm[size_t(row) * nb + grp * GRP + lane]) : -INFINITY;
    g = simd_max(g);
    if (lane == 0) gm[size_t(row) * (nb / GRP) + grp] = g;
"""

_SELECT = """
    constexpr uint NSEL = %(NSEL)d;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint i = thread_position_in_grid.x >> 5;
    const uint row = thread_position_in_grid.y;
    const uint nb = uint(bm_shape[1]);
    const uint ng = uint(gm_shape[1]);
    const device float* b = bm + size_t(row) * nb;
    const device float* g = gm + size_t(row) * ng;
    const float v = fn_san(b[i]);
    uint ahead = 0u;
    for (uint q = lane; q < ng; q += 32) ahead += (g[q] > v) ? 1u : 0u;
    if (simd_sum(ahead) >= NSEL) return;            // 64 groups, hence 64 blocks, are strictly better
    const uint per = nb / 32;
    const uint j0 = lane * per;
    uint cnt = 0u;
    for (uint q = 0; q < per; ++q) {
        const uint j = j0 + q;
        const float u = fn_san(b[j]);
        cnt += (u > v || (u == v && j < i)) ? 1u : 0u;
    }
    const uint rank = simd_sum(cnt);
    if (lane == 0 && rank < NSEL) {
        sel[row * NSEL + rank] = i;
        if (rank == NSEL - 1) thr[row] = v;
    }
"""

_TOP = """
    constexpr uint NSEL = %(NSEL)d;
    constexpr uint BLK = %(BLOCK)d;
    constexpr uint KOUT = %(K)d;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint c = thread_position_in_grid.x >> 5;
    const uint row = thread_position_in_grid.y;
    const device uint* s = sel + row * NSEL;
    const device float* p = lp + size_t(row) * uint(lp_shape[1]);
    const uint id = s[c / BLK] * BLK + (c %% BLK);
    const float v = fn_san(p[id]);
    if (v < thr[row]) return;
    uint cnt = 0u;
    for (uint bb = lane * (NSEL / 32); bb < (lane + 1) * (NSEL / 32); ++bb) {
        const uint base = s[bb] * BLK;
        const device float* q = p + base;
        for (uint t = 0; t < BLK; ++t) {
            const float u = fn_san(q[t]);
            cnt += (u > v || (u == v && (base + t) < id)) ? 1u : 0u;
        }
    }
    const uint rank = simd_sum(cnt);
    if (lane == 0 && rank < KOUT) {
        ids[row * KOUT + rank] = int(id);
        vals[row * KOUT + rank] = v;
    }
"""


@cache
def _k(kind):
    fmt = {"BLOCK": BLOCK, "GROUP": GROUP, "NSEL": K, "K": K}
    if kind == "bmax":
        return mx.fast.metal_kernel(name="fn_block_max", input_names=["lp"], output_names=["bm", "gm"],
                                    source=_BLOCK_MAX % fmt, header=_SAN)
    if kind == "gmax":
        return mx.fast.metal_kernel(name="fn_group_max", input_names=["bm"], output_names=["gm"],
                                    source=_GROUP_MAX % fmt, header=_SAN)
    if kind == "select":
        return mx.fast.metal_kernel(name="fn_select_blocks", input_names=["bm", "gm"], output_names=["sel", "thr"],
                                    source=_SELECT % fmt, header=_SAN)
    return mx.fast.metal_kernel(name="fn_top64", input_names=["lp", "sel", "thr"], output_names=["ids", "vals"],
                                source=_TOP % fmt, header=_SAN)


def block_max(lp):
    """lp (rows, V) float32 -> block maxima (rows, V/64) and group maxima (rows, V/1024)."""
    r, v = lp.shape
    nb = v // BLOCK
    ng = nb // GROUP
    return _k("bmax")(inputs=[lp], grid=(32 * GROUP * ng, r, 1), threadgroup=(32 * GROUP, 1, 1),
                      output_shapes=[(r, nb), (r, ng)], output_dtypes=[mx.float32, mx.float32])


def group_max(bm):
    r, nb = bm.shape
    ng = nb // GROUP
    return _k("gmax")(inputs=[bm], grid=(32 * ng, r, 1), threadgroup=(32, 1, 1), output_shapes=[(r, ng)],
                      output_dtypes=[mx.float32])[0]


def select_blocks(bm, gm=None):
    """bm (rows, blocks) float32 -> sel (rows, 64) uint32 block indices by descending maximum (lower index first on
    ties) and thr (rows,) float32, the 64th best maximum."""
    r, nb = bm.shape
    if gm is None:
        gm = group_max(bm)
    return _k("select")(inputs=[bm, gm], grid=(32 * nb, r, 1), threadgroup=(32, 1, 1), output_shapes=[(r, K), (r,)],
                        output_dtypes=[mx.uint32, mx.float32])


def top_tokens(lp, sel, thr):
    r = lp.shape[0]
    return _k("top")(inputs=[lp, sel, thr], grid=(32 * K * BLOCK, r, 1), threadgroup=(32, 1, 1),
                     output_shapes=[(r, K), (r, K)], output_dtypes=[mx.int32, mx.float32])


def eligible(lp) -> bool:
    return (
        lp.ndim == 2 and lp.dtype == mx.float32 and 1 <= lp.shape[0] <= 8
        and lp.shape[1] % (32 * BLOCK * GROUP) == 0 and lp.shape[1] >= 4 * K * BLOCK * GROUP
        and mx.default_device() == mx.gpu
    )


def eligible_blocks(bm) -> bool:
    return (
        bm.ndim == 2 and bm.dtype == mx.float32 and 1 <= bm.shape[0] <= 8 and bm.shape[1] % (32 * GROUP) == 0
        and bm.shape[1] >= 4 * K * GROUP and mx.default_device() == mx.gpu
    )


def top64(lp):
    """ids (rows, 64) int32 and values (rows, 64) float32 of the 64 largest entries of each row: descending, lower id
    first among equal values. Same result as omlx.utils.sampling.fused_topk_logprobs(lp, 64, normalize=False)."""
    bm, gm = block_max(lp)
    sel, thr = select_blocks(bm, gm)
    return top_tokens(lp, sel, thr)
