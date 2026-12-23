# SPDX-License-Identifier: Apache-2.0
"""Install fastnano's exact decode-path accelerations into a loaded oMLX mistral_large5 model (monkeypatch overlay)."""
import os
import time

import mlx.core as mx

from omlx.patches.mistral_large5 import gdp as G
from omlx.patches.mistral_large5 import moe as M
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from . import gdpconv as GC
from . import kernels as K
from . import router as R

_W2T = {}          # id(SwitchClampedReLU2MLP) -> (wt, st)
_STATE = {
    "sparse_w2": True,
    "router": os.environ.get("FASTNANO_ROUTER", "1") != "0",
    "gdpconv": os.environ.get("FASTNANO_GDPCONV", "1") != "0",
    "dedup": os.environ.get("FASTNANO_DEDUP", "0") != "0",       # bit-exact, but no faster: the kernel is not read-bound
    "installed": False,
}
_ORIG = {}


NB_OVERRIDE = [0]          # tests: force the sparse kernel's group size (mask words per simdgroup)


def _nb_for(rows: int) -> int:
    if NB_OVERRIDE[0]:
        return NB_OVERRIDE[0]
    return 4 if rows <= 4 else 8


def _switch_call(self, x, indices, scores=None, weighted_sum=False):
    t = _W2T.get(id(self))
    if (
        t is None
        or not _STATE["sparse_w2"]
        or not weighted_sum
        or self.training
        or x.dtype != mx.bfloat16
        or x.ndim != 3
        or x.shape[-1] != 768
        or not (1 <= x.shape[0] * x.shape[1] <= 16)
        or indices.shape != (*x.shape[:2], 10)
    ):
        return _ORIG["switch_call"](self, x, indices, scores=scores, weighted_sum=weighted_sum)
    w = self.w1
    rows = x.shape[0] * x.shape[1]
    if _STATE["dedup"] and 2 <= rows <= 4:                  # tokens of one pass share about a third of their experts
        h, mask = K.relu2_mask_dd(x, w.weight, w.scales, indices, self.clamp_scale)
    else:
        h, mask = K.relu2_mask(x, w.weight, w.scales, indices, self.clamp_scale)
    return K.w2t_sparse_v3(h, mask, t[0], t[1], indices, scores, nb=_nb_for(x.shape[0] * x.shape[1]))


def _route(self, router_input):
    if _STATE["router"]:
        logits = self.gate(router_input)
        if R.eligible(self, logits):
            return R.route(logits, self.router_biases, self.routed_scaling_factor, self.top_k)
    return _ORIG["route"](self, router_input)


def _gdp_call(self, x, mask=None, cache=None, gdn_sink=None):
    """MistralGDPAttention.__call__ for short cached steps, with concatenate + conv + SiLU as one kernel. Everything
    else is the stock sequence of calls."""
    if (
        not _STATE["gdpconv"]
        or mask is not None
        or cache is None
        or cache[0] is None
        or cache.lengths is not None
        or x.ndim != 3
        or x.shape[0] != 1
        or not (1 <= x.shape[1] <= 8)
        or x.dtype != mx.bfloat16
        or self.conv_kernel_size != 4
        or self.conv1d.weight.dtype != mx.bfloat16
        or cache[0].shape != (1, 3, self.conv_dim)
        or self.q_dim + self.k_dim + self.v_dim != self.conv_dim
        or cache[0].dtype != mx.bfloat16
        or "bias" in self.conv1d
        or mx.default_device() != mx.gpu
    ):
        return _ORIG["gdp_call"](self, x, mask=mask, cache=cache, gdn_sink=gdn_sink)
    batch, seq_len, _ = x.shape
    qkv_gate = self.wqkv_gate(x)
    decay_beta = self.w_decay_beta(x)
    decay = decay_beta[..., : self.num_v_heads]
    beta_logits = decay_beta[..., self.num_v_heads :].reshape(batch, seq_len, self.num_v_heads, self.num_householder)

    conv_input, q, k, v, gate = GC.conv_silu(
        mx.contiguous(cache[0]), mx.contiguous(qkv_gate), self.conv1d.weight, self.q_dim, self.k_dim, self.v_dim
    )
    cache[0] = conv_input[:, -(self.conv_kernel_size - 1) :, :]

    q = q.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
    k = k.reshape(batch, seq_len, self.num_k_heads, self.num_householder, self.head_k_dim)
    v = v.reshape(batch, seq_len, self.num_v_heads, self.num_householder, self.head_v_dim)
    g, beta = G._gdp_gates(decay, beta_logits, self.A_log, self.dt_bias, self.decay_lower_bound)

    state = cache[1]
    capture_snapshot = gdn_sink is not None and 1 < seq_len <= 8
    out, state_out = G.gdp_recurrence(q, k, v, g, beta, state=state, mask=None, return_all_states=capture_snapshot)
    if capture_snapshot:
        new_state = state_out[:, -1]
        gdn_sink.append(("snapshot", state_out, conv_input, self.conv_kernel_size))
    else:
        new_state = state_out
        if gdn_sink is not None:
            gdn_sink.append((q, k, v, g, beta, state, conv_input, self.conv_kernel_size, None))
    cache[1] = new_state
    cache.advance(seq_len)

    out = out.reshape(batch, seq_len, self.output_dim)
    out = self.o_norm(out, gate)
    return self.o_proj(out)


def install(model, *, sparse_w2=True, verbose=True):
    """Build column-major expert down-projection copies and patch the routed-expert fast path."""
    lm = getattr(model, "language_model", model)
    t0 = time.perf_counter()
    mods = []
    layers = list(lm.model.layers)
    if "mtp" in lm:
        layers += list(lm.mtp.layers)
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, M.MistralLatentMoE):
            mods.append(mlp.switch_mlp)
    n = 0
    if sparse_w2:
        for sw in mods:
            w1, w2 = sw.w1, sw.w2
            ok = (
                type(w1) is QuantizedSwitchLinear and type(w2) is QuantizedSwitchLinear
                and w1.mode == w2.mode == "mxfp4" and w1.bits == w2.bits == 4 and w1.group_size == w2.group_size == 32
                and w1.weight.shape[1:] == (4096, 96) and w2.weight.shape[1:] == (768, 512)
                and w2.scales.shape[1:] == (768, 128) and "bias" not in w1 and "bias" not in w2
            )
            if not ok or id(sw) in _W2T:
                continue
            wt, st = K.transpose_mxfp4(w2.weight, w2.scales)
            mx.eval(wt, st)
            _W2T[id(sw)] = (wt, st)
            n += 1
            mx.clear_cache()
    if not _STATE["installed"]:
        _ORIG["switch_call"] = M.SwitchClampedReLU2MLP.__call__
        M.SwitchClampedReLU2MLP.__call__ = _switch_call
        _ORIG["route"] = M.MistralLatentMoE._route
        M.MistralLatentMoE._route = _route
        _ORIG["gdp_call"] = G.MistralGDPAttention.__call__
        G.MistralGDPAttention.__call__ = _gdp_call
        _STATE["installed"] = True
    _STATE["sparse_w2"] = bool(sparse_w2)
    # per-layer compiled decode blocks captured the old code paths
    for l in lm.model.layers:
        for k in [k for k in l.__dict__ if k.startswith("_gdp_block_")]:
            object.__delattr__(l, k)
    if verbose:
        print(f"[fastnano] sparse expert down-projection on {n} MoE layers ({time.perf_counter()-t0:.1f}s, active {mx.get_active_memory()/1e9:.1f} GB)", flush=True)
    return model


def set_enabled(model, *, sparse_w2=None, router=None, gdpconv=None, dedup=None):
    lm = getattr(model, "language_model", model)
    if sparse_w2 is not None:
        _STATE["sparse_w2"] = bool(sparse_w2)
    if router is not None:
        _STATE["router"] = bool(router)
    if gdpconv is not None:
        _STATE["gdpconv"] = bool(gdpconv)
    if dedup is not None:
        _STATE["dedup"] = bool(dedup)
    for l in lm.model.layers:
        for k in [k for k in l.__dict__ if k.startswith("_gdp_block_")]:
            object.__delattr__(l, k)
