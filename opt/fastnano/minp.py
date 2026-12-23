# SPDX-License-Identifier: Apache-2.0
"""Sparse-support speculative verification and draft sampling for min-p samplers.

oMLX's Lightning-MTP loop has sparse paths only for top-k (<= 64) and nucleus samplers. With the sampler Mistral
recommends for this model (temperature 1, min_p 0.005, no top-k) every cycle runs roughly fifty vocabulary-wide
(262,144-entry) array ops for the acceptance test, the residual draws and the bonus draw, each a dependent GPU dispatch.

The min-p support is tiny (median 4 tokens, 99th percentile 38), so the same distributions are computed here on the
top-64 candidates, with the very same arithmetic and dtypes as the dense path. When the 64th candidate still passes the
min-p cut the cycle is flagged inexact and oMLX's existing fallback redraws it densely, so the sampled distribution is
unchanged. The draft proposal q is the head's min-p distribution restricted to its top 64, which is a valid proposal
for speculative sampling whatever its support.
"""
import math
import os
import threading
from functools import cache

import mlx.core as mx

from . import topk as TK

K = 64
_local = threading.local()
_ORIG = {}
stats = {"verify": 0, "draft": 0, "fast_topk": 0, "compact": 0}
state = {
    "topk": os.environ.get("FASTNANO_TOPK", "1") != "0",       # counting top-64 (topk.py) instead of oMLX's fused top-k
    "compile": os.environ.get("FASTNANO_COMPILE", "1") != "0",  # verify / draft sampling as mx.compile'd graphs
}


def _eligible(sampler) -> bool:
    try:
        temp = float(getattr(sampler, "temp", 0.0) or 0.0)
        min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
        top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
        return (
            temp > 0.0
            and 0.0 < min_p <= 1.0
            and not 0.0 < top_p < 1.0
            and int(getattr(sampler, "top_k", 0) or 0) == 0
            and float(getattr(sampler, "xtc_probability", 0.0) or 0.0) <= 0.0
            and int(getattr(sampler, "min_tokens_to_keep", 1) or 1) == 1
        )
    except (TypeError, ValueError):
        return False


def support(lp, sampler):
    """Min-p filtered, temperature-scaled distribution of each row of ``lp`` on its top-K candidates.

    Returns ids (..., K) int32, logp (..., K) float32 (-inf for dropped candidates) and a scalar ``exact`` that is true
    when the weakest candidate of every row is dropped (then every token outside the candidates is dropped as well).
    """
    if state["topk"] and K == TK.K and lp.ndim == 2 and TK.eligible(lp):
        ids, cand = TK.top64(lp)                                 # same ids and the same float32 values, see test_topk.py
        stats["fast_topk"] += 1
    else:
        from omlx.utils.sampling import fused_topk_logprobs

        ids, _ = fused_topk_logprobs(lp, K, normalize=False)
        cand = mx.take_along_axis(lp, ids, axis=-1)              # the values the dense path sees, in its dtype
    cutoff = cand[..., :1] + math.log(float(sampler.min_p))      # apply_min_p: max + log(min_p)
    drop = cand < cutoff
    exact = mx.all(drop[..., -1])
    scaled = (mx.where(drop, -float("inf"), cand) * (1.0 / float(sampler.temp))).astype(mx.float32)
    logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    return ids.astype(mx.int32), logp, exact


class _Params:
    def __init__(self, min_p, temp):
        self.min_p, self.temp = min_p, temp


@cache
def _compiled(kind, min_p, temp):
    """The acceptance test / the draft draw as one compiled graph: the same primitives in the same order (so the same
    random numbers and the same results), with every run of elementwise ops fused into a single kernel. The ~95 tiny
    dependent dispatches of a verify step sit between the pass and the host's one sync of the cycle."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    sampler = _Params(min_p, temp)

    def verify(lp, drafts, q_ids, q_logq):
        ids, logp, exact = support(lp, sampler)
        packet = bg._verify_on_support(ids, logp, drafts, bg.SparseDraftQ(q_ids, q_logq, int(lp.shape[-1])))
        return mx.concatenate([packet, exact.astype(mx.int32).reshape(1)])

    def draft(lp):
        ids, logq, _ = support(lp, sampler)
        pick = mx.random.categorical(logq)
        return mx.take_along_axis(ids, pick[:, None], axis=-1).reshape(-1), ids.reshape(-1), logq

    return mx.compile(verify if kind == "verify" else draft, inputs=[mx.random.state], outputs=[mx.random.state])


def _verify_stochastic(sampler, combined_lp, drafts, draft_accept_lps):
    k = int(drafts.shape[0])
    if k > 0 and _eligible(sampler) and combined_lp.shape[-1] > 4 * K:
        from omlx.patches.mlx_lm_mtp import batch_generator as bg

        if state["compile"] and combined_lp.ndim == 2 and type(draft_accept_lps) is bg.SparseDraftQ:
            stats["verify"] += 1
            return _compiled("verify", float(sampler.min_p), float(sampler.temp))(
                combined_lp[: k + 1], drafts, draft_accept_lps.ids, draft_accept_lps.logq
            )
        ids, logp, exact = support(combined_lp[: k + 1], sampler)
        packet = bg._verify_on_support(ids, logp, drafts, draft_accept_lps)
        stats["verify"] += 1
        return mx.concatenate([packet, exact.astype(mx.int32).reshape(1)])
    return _ORIG["_verify_stochastic"](sampler, combined_lp, drafts, draft_accept_lps)


def _sparse_top_k(sampler) -> int:
    if getattr(_local, "draft", False) and _eligible(sampler):
        return K
    return _ORIG["_sparse_top_k"](sampler)


def _sample_draft_sparse(sampler, lp, top_k: int):
    from . import draft as FD

    cand = FD.take_candidates()                              # set by the screened projection this lp came from
    if _eligible(sampler):
        if cand is not None and getattr(_local, "draft", False) and lp.ndim == 2 and lp.shape[0] == 1:
            stats["draft"] += 1
            stats["compact"] += 1
            return FD._draw(float(sampler.min_p), float(sampler.temp))(*cand)
        if state["compile"] and lp.ndim == 2:
            stats["draft"] += 1
            return _compiled("draft", float(sampler.min_p), float(sampler.temp))(lp)
        ids, logq, _ = support(lp, sampler)
        pick = mx.random.categorical(logq)
        token = mx.take_along_axis(ids, pick[:, None], axis=-1).reshape(-1)
        stats["draft"] += 1
        return token, ids.reshape(-1), logq
    return _ORIG["_sample_draft_sparse"](sampler, lp, top_k)


def _chain_next_drafts(*args, **kwargs):
    from . import draft as FD

    _local.draft = True
    try:
        return _ORIG["_chain_next_drafts"](*args, **kwargs)
    finally:
        _local.draft = False
        FD.drop_candidates()


def install(verify: bool = True, draft: bool = True) -> None:
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    if _ORIG:
        return
    for name in ("_verify_stochastic", "_sparse_top_k", "_sample_draft_sparse", "_chain_next_drafts"):
        _ORIG[name] = getattr(bg, name)
    if verify:
        bg._verify_stochastic = _verify_stochastic
    if draft:
        bg._sparse_top_k = _sparse_top_k
        bg._sample_draft_sparse = _sample_draft_sparse
        bg._chain_next_drafts = _chain_next_drafts
