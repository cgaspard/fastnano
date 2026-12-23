# SPDX-License-Identifier: Apache-2.0
"""MTP fold for the either-outcome draft chain: both entries enter the attention (their keys and values are cached),
but only the entry the draft is read from goes through the MoE and the final norm.

oMLX's forward computes the whole block for every entry. With two entries folded and one of them read, the second
entry's MoE (router, shared expert, 10 routed experts) is work nobody uses: a one-block model has no later layer that
reads it, and the attention cache only holds what is computed before the MoE.
"""
import os

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

state = {"enabled": os.environ.get("FASTNANO_ROWFOLD", "1") != "0", "calls": 0}
_ORIG = {}


def eligible(mtp):
    return (len(mtp.layers) == 1 and mtp.norm_e is not None and mtp.norm_h is not None
            and getattr(mtp.layers[0], "has_shortcut", False) and mtp.layers[0].self_attn.has_indexer
            and hasattr(mtp.layers[0].mlp, "shortcut_norm") and mtp.layers[0].mlp.shortcut_norm is not None)


def fold_select(mtp, inputs_embeds, hidden_states, cache, row):
    """Same values as mtp(inputs_embeds, hidden_states, cache)[:, row] (shape [1, 1, D]); cache updated for all entries.
    row: an index array of shape (1,) (may be lazy), or None for the last entry."""
    layer = mtp.layers[0]
    x = mtp.eagle_linear(mx.concatenate([mtp.norm_e(inputs_embeds), mtp.norm_h(hidden_states)], axis=-1))
    mask = create_attention_mask(x, cache[0])
    attn_out, _ = layer.self_attn(layer.input_layernorm(x), mask=mask, cache=cache[0:2])
    if row is None:
        x1, a1 = x[:, -1:], attn_out[:, -1:]
    else:
        x1, a1 = mx.take(x, row, axis=1), mx.take(attn_out, row, axis=1)   # [1, 1, D]
    res1 = x1 + a1
    ffn = layer.mlp(layer.post_attention_layernorm(res1), layer.mlp.shortcut_norm(x1))
    return mtp.norm(res1 + ffn)


def _mtp_forward(self, h, input_ids, cache=None, return_hidden=False, logits_keep=0):
    """The loop's fold of the committed tokens asks for the last entry only (logits_keep=1) and reads only the last row of
    the returned hidden state: give it exactly that row."""
    if (
        state["enabled"] and logits_keep == 1 and return_hidden and input_ids.ndim == 2 and input_ids.shape[1] >= 2
        and h.ndim == 3 and h.shape[1] == input_ids.shape[1] and cache is not None and len(cache) == 2
        and all(type(c) is KVCache for c in cache) and "mtp" in self and eligible(self.mtp)
    ):
        state["calls"] += 1
        out = fold_select(self.mtp, self.model.embed_tokens(input_ids), h, cache, None)
        return self._project_mtp_draft_logits(out), out
    return _ORIG["mtp_forward"](self, h, input_ids, cache, return_hidden, logits_keep)


def install(lm):
    from omlx.patches.mistral_large5 import language as L

    if "mtp_forward" not in _ORIG:
        _ORIG["mtp_forward"] = L.LanguageModel.mtp_forward
        L.LanguageModel.mtp_forward = _mtp_forward
