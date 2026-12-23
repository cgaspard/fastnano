# SPDX-License-Identifier: Apache-2.0
"""Context-copy (prompt-lookup) draft policy for Mistral 5 Nano.

The loop's ContextCopy proposes a copy when the context tail repeats an earlier stretch for 12 tokens (7 tokens, or 15
after a 64-token verbatim run). Those thresholds were tuned on another model. On this one a copy cycle costs about
17 ms + 1.2 ms per drafted token against ~20 ms for an MTP cycle that yields 2-3 tokens, and whether a copy pays depends
on the text: in a file being rewritten a 6-token match is enough, in text that repeats with small changes even a
12-token match loses to the MTP head (copy_policy.py on recorded runs).

A copied draft is deterministic, so once the next tokens are known it is also known how many tokens any copy proposed
at an earlier point would have had accepted - whether or not it was proposed. This policy keeps, per request and per
match-length bucket, a running estimate of that count for a few copy lengths (scored for every cycle, for free), and of
what MTP cycles yield at such points, and proposes the copy length with the best expected tokens per ms when it beats
the MTP estimate. The drafts stay ordinary copy drafts: the target verifies them (acceptance p(token)), so the output
distribution is untouched; only speed depends on the policy.
"""
from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger("fastnano")

LENGTHS = (3, 5, 7, 15)
BUCKETS = (5, 6, 8, 12, 16, 32, 64)                       # lower bounds of the match-length buckets
# expected accepted tokens of a copy of LENGTHS tokens, by bucket (18 recorded runs, 9 kinds of prompt)
PRIOR = {
    5: (1.3, 1.8, 2.1, 2.4), 6: (1.6, 2.1, 2.6, 3.4), 8: (2.0, 2.9, 3.6, 5.2), 12: (2.1, 3.2, 4.1, 6.6),
    16: (2.6, 4.0, 5.3, 9.3), 32: (2.9, 4.7, 6.5, 12.8), 64: (3.0, 4.9, 6.9, 14.6),
}
# tokens per MTP cycle at such points (measured up to 11-token matches; the loop always copied beyond that)
MTP_PRIOR = {5: 2.8, 6: 2.9, 8: 2.9, 12: 3.0, 16: 3.1, 32: 3.2, 64: 3.3}
COST_MTP = 20.0                                           # ms, MTP cycle at a point with a match (adaptive depth, mostly 2-3)
COST_BASE, COST_ROW = 17.06, 1.177                        # ms, copy cycle = base + per drafted token (7: 25.3, 15: 34.7)
ALPHA = float(os.environ.get("FASTNANO_COPY_ALPHA", "0.12"))
MARGIN = float(os.environ.get("FASTNANO_COPY_MARGIN", "1.05"))
MIN_MATCH = BUCKETS[0]
_MAX_PENDING = 64
stats = {"copies": 0, "tokens": 0, "scored": 0}


def cost(length: int) -> float:
    return COST_BASE + COST_ROW * length


def bucket(n: int):
    b = None
    for lo in BUCKETS:
        if n >= lo:
            b = lo
    return b


class _State:
    __slots__ = ("acc", "mtp", "pending", "last", "n_last")

    def __init__(self):
        self.acc = {b: list(v) for b, v in PRIOR.items()}
        self.mtp = dict(MTP_PRIOR)
        self.pending = []                                 # (tail index, source end, bucket, source tokens available)
        self.last = None                                  # bucket of the last anchor when it went to the MTP head
        self.n_last = 0


def _state(cc) -> _State:
    st = cc.__dict__.get("_fastnano_copy")
    if st is None:
        st = cc.__dict__["_fastnano_copy"] = _State()
    return st


def _score(st: _State, ids) -> None:
    """Score earlier anchors' would-be copies against the tokens that followed them."""
    n = len(ids)
    keep = []
    for tail, end, b, avail in st.pending:
        horizon = min(LENGTHS[-1], avail)
        c = 0
        while c < horizon and tail + 1 + c < n and ids[end + 1 + c] == ids[tail + 1 + c]:
            c += 1
        if c < horizon and tail + 1 + c >= n:             # ran out of generated tokens before a verdict
            keep.append((tail, end, b, avail))
            continue
        acc = st.acc[b]
        for j, length in enumerate(LENGTHS):
            if length <= avail:
                acc[j] += ALPHA * (min(c, length) - acc[j])
        stats["scored"] += 1
    st.pending = keep[-_MAX_PENDING:]


def _best_match(cc, CC):
    """The loop's own matching rule (3-gram index, newest of the 32 latest occurrences on ties): (source end, length)."""
    ids = cc._ids
    n = len(ids)
    key = CC._key(ids[-3], ids[-2], ids[-1])
    candidates = list(reversed(cc._recent.get(key, ())[-CC._CANDIDATES:]))
    if len(candidates) < CC._CANDIDATES:
        lo = int(np.searchsorted(cc._sorted_keys, key, "left"))
        hi = int(np.searchsorted(cc._sorted_keys, key, "right"))
        lo = max(lo, hi - (CC._CANDIDATES - len(candidates)))
        candidates.extend(reversed(cc._sorted_ends[lo:hi].tolist()))
    best_end, best_len = -1, 0
    tail = n - 1
    for end in candidates[:CC._CANDIDATES]:
        if end >= tail:
            continue
        length = 3
        cap = min(CC._MAX_MATCH, end + 1)
        while length < cap and ids[end - length] == ids[tail - length]:
            length += 1
        if length > best_len:
            best_end, best_len = end, length
            if length == CC._MAX_MATCH:
                break
    return best_end, best_len


def propose(cc, limit: int, wide_limit=None, CC=None):
    if CC is None:
        from omlx.patches.mlx_lm_mtp import context_copy as CC
    st = _state(cc)
    ids = cc._ids
    n = len(ids)
    grown = n - st.n_last
    if grown < 0 or grown > LENGTHS[-1] + 2:              # the index was rebuilt from another history: start the bookkeeping over
        st.pending = []
    elif st.last is not None and 0 < grown <= 5:          # the cycle since the last call was an MTP cycle at a match
        st.mtp[st.last] += ALPHA * (grown - st.mtp[st.last])
    st.last, st.n_last = None, n
    if st.pending:
        _score(st, ids)
    if n <= MIN_MATCH + 1:
        return []
    best_end, best_len = _best_match(cc, CC)
    b = bucket(best_len)
    if b is None:
        return []
    tail = n - 1
    avail = tail - best_end                               # source tokens that exist now
    st.pending.append((tail, best_end, b, avail))
    cap = limit if wide_limit is None else max(limit, wide_limit)
    acc = st.acc[b]
    best_rate, best_take = 0.0, 0
    for j, length in enumerate(LENGTHS):
        if length > 7 and not cc._wide_window:
            continue
        take = min(length, avail, cap if length > 7 else limit)
        if take < CC._MIN_COPY:
            continue
        expect = acc[j] if take == length else acc[j] * take / length
        rate = (expect + 1.0) / cost(take)
        if rate > best_rate:
            best_rate, best_take = rate, take
    if best_take and best_rate > MARGIN * st.mtp[b] / COST_MTP:
        stats["copies"] += 1
        stats["tokens"] += best_take
        return ids[best_end + 1 : best_end + 1 + best_take]
    st.last = b
    return []


def install() -> bool:
    from omlx.patches.mlx_lm_mtp import context_copy as CC

    if getattr(CC.ContextCopy, "_fastnano_policy", False):
        return True
    CC.ContextCopy._fastnano_orig_propose = CC.ContextCopy.propose

    def _propose(self, limit, wide_limit=None):
        try:
            return propose(self, limit, wide_limit, CC)
        except Exception:                                 # a draft policy must never break generation
            logger.exception("fastnano: copy policy failed; back to the loop's own")
            CC.ContextCopy.propose = CC.ContextCopy._fastnano_orig_propose
            return CC.ContextCopy._fastnano_orig_propose(self, limit, wide_limit)

    CC.ContextCopy.propose = _propose
    CC.ContextCopy._fastnano_policy = True
    return True


def uninstall() -> None:
    from omlx.patches.mlx_lm_mtp import context_copy as CC

    if getattr(CC.ContextCopy, "_fastnano_policy", False):
        CC.ContextCopy.propose = CC.ContextCopy._fastnano_orig_propose
        CC.ContextCopy._fastnano_policy = False
