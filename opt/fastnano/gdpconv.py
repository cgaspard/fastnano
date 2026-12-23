# SPDX-License-Identifier: Apache-2.0
"""GDP mixer: conv-window concatenation + depthwise conv (kernel 4) + SiLU + the q/k/v/gate splits in one kernel.

The stock path concatenates the cached window with the new rows, convolves, applies a fused sigmoid*x and then copies
the q, k, v and gate column ranges out of the row-interleaved result, each step its own GPU dispatch, on 18,432 columns
and a handful of rows. One thread per (column, row) does the same arithmetic: float32 accumulation of the four taps in
order, rounded to bfloat16, then MLX's bfloat16 sigmoid and multiply; each range lands in its own contiguous output.
"""
import mlx.core as mx

_SOURCE = """
    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint T = dims[0];
    const uint D = dims[1];
    const uint C = dims[2];
    const uint QD = dims[3];
    const uint KD = dims[4];
    if (c >= C) {
        if (r < T && c < D) {
            gate[size_t(r) * (D - C) + (c - C)] = x[size_t(r) * D + c];
        }
        return;
    }
    const bfloat16_t v0 = (r < 3u) ? state[size_t(r) * C + c] : x[size_t(r - 3u) * D + c];
    cin[size_t(r) * C + c] = v0;
    if (r < T) {
        float acc = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            const uint rr = r + j;
            const bfloat16_t a = (rr < 3u) ? state[size_t(rr) * C + c] : x[size_t(rr - 3u) * D + c];
            acc += static_cast<float>(a) * static_cast<float>(w[c * 4u + j]);
        }
        const bfloat16_t u = static_cast<bfloat16_t>(acc);
        const auto sy = 1 / (1 + metal::precise::exp(metal::abs(u)));      // MLX's Sigmoid, verbatim, in bfloat16
        const bfloat16_t s = (u < 0) ? sy : 1 - sy;
        const bfloat16_t o = u * s;
        if (c < QD) {
            q[size_t(r) * QD + c] = o;
        } else if (c < QD + KD) {
            k[size_t(r) * KD + (c - QD)] = o;
        } else {
            v[size_t(r) * (C - QD - KD) + (c - QD - KD)] = o;
        }
    }
"""
_K = []


def conv_silu(state, x, w, q_dim, k_dim, v_dim):
    """state (1, 3, C) cached window, x (1, T, D) rows of the wqkv_gate projection (C conv channels, then the gate
    columns), w (C, 4, 1). Returns conv_input (1, 3 + T, C), q (1, T, q_dim), k (1, T, k_dim), v (1, T, v_dim) of
    silu(conv) and gate (1, T, D - C); all bfloat16, each contiguous."""
    if not _K:
        _K.append(mx.fast.metal_kernel(
            name="fn_gdp_conv_silu_split", input_names=["state", "x", "w", "dims"],
            output_names=["cin", "q", "k", "v", "gate"], source=_SOURCE,
        ))
    T, D = x.shape[1], x.shape[2]
    C = q_dim + k_dim + v_dim
    bf = mx.bfloat16
    gx = ((D + 255) // 256) * 256
    return _K[0](
        inputs=[state, x, w, mx.array([T, D, C, q_dim, k_dim], dtype=mx.uint32)],
        grid=(gx, T + 3, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, T + 3, C), (1, T, q_dim), (1, T, k_dim), (1, T, v_dim), (1, T, D - C)],
        output_dtypes=[bf, bf, bf, bf, bf],
    )
