# SPDX-License-Identifier: Apache-2.0
"""Router tail in one kernel: scores, top-10 selection, renormalised routing weights.

The stock path is five dispatches per MoE layer (sigmoid + bias keys, sort, gather, sum, scale). Each is a few KB of
work, so the cost is the dispatches themselves. One threadgroup of 512 threads per token does the same arithmetic:
float32 sigmoid of the bfloat16 router logits, key = score + bias, experts ordered by descending key (ties by lower
index), weights = score / max(sum, 1e-20) * scale with the sum taken in that order.
"""
import mlx.core as mx

_SOURCE = """
    const uint t = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    threadgroup float key_sh[512];
    threadgroup float sc_sh[512];
    threadgroup float sel_sh[TOPK];

    const float x = float(logits[size_t(row) * 512 + t]);
    const float y = 1 / (1 + metal::precise::exp(metal::abs(x)));       // MLX's Sigmoid, verbatim
    const float s = (x < 0) ? y : 1 - y;
    const float k = s + bias[t];
    key_sh[t] = k;
    sc_sh[t] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rank = 0u;
    for (uint j = 0; j < 512; ++j) {
        const float kj = key_sh[j];
        rank += (kj > k || (kj == k && j < t)) ? 1u : 0u;
    }
    if (rank < TOPK) {
        inds[size_t(row) * TOPK + rank] = t;
        sel_sh[rank] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t < TOPK) {
        float sum = sel_sh[0];
        for (uint j = 1; j < TOPK; ++j) {
            sum += sel_sh[j];
        }
        weights[size_t(row) * TOPK + t] = (sel_sh[t] / metal::max(sum, 1e-20f)) * scale[0];
    }
"""

_K = {}
_SCALE = {}


def route(logits, bias, scale: float, top_k: int = 10):
    """logits (b, t, 512) bfloat16 -> inds (b, t, top_k) uint32, weights (b, t, top_k) float32."""
    k = _K.get(top_k)
    if k is None:
        k = _K[top_k] = mx.fast.metal_kernel(
            name=f"fn_route_top{top_k}", input_names=["logits", "bias", "scale"], output_names=["inds", "weights"],
            source=_SOURCE.replace("TOPK", str(top_k)),
        )
    sc = _SCALE.get(scale)
    if sc is None:
        sc = _SCALE[scale] = mx.array([scale], dtype=mx.float32)
    b, t = logits.shape[:2]
    inds, weights = k(
        inputs=[logits, bias, sc], grid=(512, b * t, 1), threadgroup=(512, 1, 1),
        output_shapes=[(b, t, top_k), (b, t, top_k)], output_dtypes=[mx.uint32, mx.float32],
    )
    return inds, weights


def eligible(moe, logits) -> bool:
    return (
        not moe.training
        and logits.ndim == 3
        and logits.shape[-1] == 512
        and 1 <= logits.shape[0] * logits.shape[1] <= 16
        and logits.dtype == mx.bfloat16
        and moe.scoring_func == "sigmoid"
        and moe.router_bias_space != "logit"
        and moe.norm_topk_prob
        and moe.router_biases is not None
        and moe.router_biases.dtype == mx.float32
        and moe.top_k <= 16
        and mx.default_device() == mx.gpu
    )
