# SPDX-License-Identifier: Apache-2.0
"""Per-cycle wiring of the fastnano pieces into oMLX's Lightning-MTP loop.

  * decides, per verify cycle, whether the two-stage output head (head.py) and the screened draft head (draft.py) may
    be used: only when nothing reads the tail of the distribution (no logit processors, min-p or greedy sampler, no
    logprobs requested);
  * prebuilds and submits the NEXT verify pass before returning to the caller, so the GPU works while the host emits
    this cycle's tokens. The pass runs on forked cache objects; the live cache keeps the committed state until the
    next cycle adopts the fork, so stopping, cancelling or falling back between cycles needs no undo.
"""
import copy
import logging
import math
import os
import threading
import weakref
import time

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from . import draft as FD
from . import head as FH
from . import mtpfold as MF

logger = logging.getLogger("fastnano")
_ORIG = {}
_local = threading.local()
opts = {
    "head": os.environ.get("FASTNANO_HEAD", "1") != "0",
    "draft": os.environ.get("FASTNANO_DRAFT", "1") != "0",
    "prebuild": os.environ.get("FASTNANO_PREBUILD", "1") != "0",
    "draft_first": os.environ.get("FASTNANO_DRAFT_FIRST", "1") != "0",
    "depth": os.environ.get("FASTNANO_DEPTH", "1") != "0",
    "spec": os.environ.get("FASTNANO_SPEC", "1") != "0",
    "unified": os.environ.get("FASTNANO_UNIFIED", "1") != "0",
    "deep": os.environ.get("FASTNANO_UNIFIED_DEEP", "1") != "0",   # either-outcome chain also with several drafts in flight / deeper chains
    "rowfold": os.environ.get("FASTNANO_ROWFOLD", "1") != "0",   # either-outcome chain: MoE only for the entry the draft is read from
    "compact": os.environ.get("FASTNANO_COMPACT", "1") != "0",   # either-outcome chain: draft draw without the dense vocabulary vector
    # chain MTP drafts behind a copied window too (0: skip them there; measured -0.2 to -0.8 ms per 16-row copy cycle, not
    # validated beyond timing runs, so the chain stays on by default)
    "copyspec": os.environ.get("FASTNANO_COPY_SPEC", "1") != "0",
}
# layers after which a verify pass is handed to the GPU while the host builds the rest (oMLX kicks at layer 8 only)
KICKS = frozenset(int(x) for x in os.environ.get("FASTNANO_KICKS", "1").split(",") if x.strip().isdigit())
stats = {"cycles": 0, "adopted": 0, "prebuilt": 0, "dropped": 0, "head_cycles": 0, "draft_cycles": 0, "spec": 0,
         "spec_hit": 0, "spec_both": 0, "rowfold": 0, "compact": 0, "spec_deep": 0}
TIMING = os.environ.get("FASTNANO_TIMING", "0") == "1"
# Context-copy drafts (the loop's prompt lookup): rows a verify window may hold, and the verbatim run after which a copy
# fills the wide window. The loop keeps 8-row windows for targets that declare no cap, and asks for a 64-token run.
# This model's compiled verify blocks cover 16 rows and its rollback replays the GDP recurrence for the accepted
# prefix (test_wide_rollback.py: nothing of a rejected row survives, bit for bit; test_loop_consistency.py).
COPY_ROWS = int(os.environ.get("FASTNANO_COPY_ROWS", "16") or 0)
COPY_WIDE_MATCH = int(os.environ.get("FASTNANO_COPY_WIDE_MATCH", "16") or 0)
_LM = {"ref": None}
FIXDEPTH = int(os.environ.get("FASTNANO_FIXDEPTH", "0") or 0)
phase = {"wait": 0.0, "post": 0.0, "build": 0.0, "submit": 0.0, "emit": 0.0, "n": 0, "_sync": 0.0, "_last": 0.0}


# --------------------------------------------------------------------------------------------------------- draft depth
class _Depth:
    """Draft depth from acceptance alone (stands in for the loop's timing-based controller on this model).

    With the next pass prebuilt, a cycle costs a stable base plus a fixed increment per extra verify row, so the choice
    needs no timing probes: score(d) = expected tokens / COST[d]. Plain decoding is never faster than depth 1 here, so
    there is no depth 0 and no hand-back to the standard step. A position that has not been drafted recently borrows
    RHO * (acceptance of the position before it)."""

    COST = (1.0, 1.0, 1.147, 1.304, 1.461, 1.618)          # measured in-process, interleaved (rt_ab.py): 15.0 / 17.2 / 19.6 ms per cycle
    RHO = 0.90
    ALPHA = 0.04
    FRESH = 48                                             # cycles an observed acceptance stays authoritative
    DEEPER = 1.0                                           # no hysteresis: on recorded traces every setting lands within 0.3% (sim_depth.py)
    observe_before_draft = False
    _prior = [0.55]                                        # every request starts from the same estimate: a seeded request repeats

    def __init__(self, max_depth):
        self.max_depth = max(1, min(int(max_depth), len(self.COST) - 1))
        self.fixed = max(0, min(FIXDEPTH, self.max_depth))    # FASTNANO_FIXDEPTH=n pins the depth (benchmarks)
        self.cur = self.fixed or 1
        self.p = [_Depth._prior[0]] + [None] * (self.max_depth - 1)
        self.age = [0] * self.max_depth
        self.cycles = 0
        self._warmup = ()                                  # read by the loop: no warmup sweep, never exits
        self.exit_streak = 0
        self.t = {}
        self.started_ts = time.monotonic()

    def _p(self, j):
        if j == 0:
            return self.p[0]
        prev = self._p(j - 1)
        if self.p[j] is None or self.age[j] > self.FRESH:
            return self.RHO * prev
        return self.p[j]

    def _score(self, d):
        expected = run = 1.0
        for j in range(d):
            run *= self._p(j)
            expected += run
        return expected / self.COST[d]

    def observe(self, used, accepted, cycle_ms=0.0, time_sample=True):
        self.cycles += 1
        used = max(0, min(int(used), self.max_depth))
        for j in range(self.max_depth):
            self.age[j] += 1
        for j in range(used):
            hit = 1.0 if j < accepted else 0.0
            base = self._p(j)
            self.p[j] = (1.0 - self.ALPHA) * base + self.ALPHA * hit
            self.age[j] = 0
            if not hit:
                break
        if self.fixed:
            return
        best = max(range(1, self.max_depth + 1), key=self._score)
        if best > self.cur:
            if self._score(best) > self.DEEPER * self._score(self.cur):
                self.cur = best
        elif best < self.cur:
            self.cur = best

    def should_exit(self):
        return False

    def describe(self):
        p = ", ".join("-" if v is None else f"{v:.2f}" for v in self.p)
        return f"fastnano depth cur={self.cur} cycles={self.cycles} p=[{p}]"


# ---------------------------------------------------------------------------------------------------------- eligibility
def head_margin(sampler, procs):
    """Margin for head.screened_logits, or None when the exact head is required."""
    if procs is not None or sampler is None or getattr(sampler, "_fastnano_exact", False):
        return None
    try:
        temp = float(getattr(sampler, "temp", 0.0) or 0.0)
        min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
        top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
        plain = (
            int(getattr(sampler, "top_k", 0) or 0) == 0
            and not 0.0 < top_p < 1.0
            and float(getattr(sampler, "xtc_probability", 0.0) or 0.0) <= 0.0
            and int(getattr(sampler, "min_tokens_to_keep", 1) or 1) == 1
        )
    except (TypeError, ValueError):
        return None
    if not plain or not hasattr(sampler, "temp"):
        return None
    if temp == 0.0:
        return FH.DELTA                                   # greedy: only the argmax is read
    if 0.0 < min_p <= 1.0:
        return -math.log(min_p) + FH.DELTA
    return None


def current(name, default=None):
    return getattr(_local, name, default)


class _Scope:
    def __init__(self, margin, draft):
        self.new = (margin, draft)

    def __enter__(self):
        self.old = (getattr(_local, "margin", None), getattr(_local, "draft", False))
        _local.margin, _local.draft = self.new

    def __exit__(self, *exc):
        _local.margin, _local.draft = self.old


# ------------------------------------------------------------------------------------------------------- cache forking
def _fork(c):
    """A cache object the next pass may advance without touching the live one. KV buffers are shared (rows past the
    live offset are don't-care), so nothing is copied."""
    t = type(c)
    if t is KVCache:
        return copy.copy(c)
    if t is ArraysCache:
        f = copy.copy(c)
        f.cache = list(c.cache)
        if c.left_padding is not None:                    # advance() updates these in place
            f.left_padding = c.left_padding + 0
        if c.lengths is not None:
            f.lengths = c.lengths + 0
        return f
    if t is CacheList:
        f = copy.copy(c)
        f.caches = tuple(_fork(s) for s in c.caches)
        return f
    raise TypeError(t.__name__)


def _adopt(live, fork):
    if type(live) is CacheList:
        for a, b in zip(live.caches, fork.caches):
            _adopt(a, b)
        return
    live.__dict__.update(fork.__dict__)


def _forkable(caches) -> bool:
    for c in caches:
        t = type(c)
        if t is CacheList:
            if not all(type(s) is KVCache for s in c.caches):
                return False
        elif t is not KVCache and t is not ArraysCache:
            return False
    return True


def _mark(c):
    """What identifies the committed state of a live cache object (held by reference, compared by identity)."""
    t = type(c)
    if t is CacheList:
        return tuple(_mark(s) for s in c.caches)
    if t is KVCache:
        return (c, c.keys, c.values, c.offset)
    return (c, tuple(c.cache), c.left_padding, c.lengths)


def _same(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, tuple):
            if not isinstance(y, tuple) or not _same(x, y):
                return False
        elif isinstance(x, int):
            if x != y:
                return False
        elif x is not y:
            return False
    return True


class _Pending:
    __slots__ = ("vr", "forks", "marks", "next_main", "drafts", "ms", "result", "combined", "spec")


class _Spec:
    __slots__ = ("key", "hist", "hist_after", "post", "pre", "both", "depth", "k", "drafts", "draft_lps",
                 "draft_accept_lps", "ids", "h1", "vocab")


# ------------------------------------------------------------------------------------ drafts for the likely outcome
class _minp_draft_scope:
    """What minp's wrapper of the loop's chain function does: mark the draft draw as such."""

    def __enter__(self):
        from . import minp as FM

        self.local = FM._local
        self.old = getattr(self.local, "draft", False)
        self.local.draft = True

    def __exit__(self, *exc):
        self.local.draft = self.old
        FD.drop_candidates()


def _undo_spec(bg, state, spec):
    """Forget a speculative draft chain: the head cache goes back to the committed history (its rows past the offset
    are never read) and the random stream to where the loop's own draft would have started."""
    hi, lo = spec.key.tolist()                              # evaluated together with the acceptance packet
    mx.random.seed((int(hi) << 32) | int(lo))               # key(seed) is the two halves of the seed
    if state.mtp_cache:
        bg._mtp_head_trim_to(state.mtp_cache, state.hist_offset)


def _both_ok(bg, gen_batch, state, sampler) -> bool:
    """Drafts drawn with the sparse min-p sampler by this model's own MTP block (plain KV head cache, no processors)."""
    from . import minp as FM

    model = gen_batch.model
    lang = bg._mtp_language_model(model)
    return (
        opts["unified"]
        and type(lang).__module__.startswith("omlx.patches.mistral_large5")
        and "mtp" in lang
        and getattr(model, "mtp_begin_cycle", None) is None
        and getattr(lang, "mtp_begin_cycle", None) is None
        and all(type(c) is KVCache for c in state.mtp_cache)
        and bg._sample_draft_sparse is FM._sample_draft_sparse
        and FM._eligible(sampler)
        and bg._proc_list(gen_batch) is None
    )


def _chain_both(bg, gen_batch, shadow, hidden_rows, result, sampler, k):
    """The next draft for EVERY outcome of a cycle with k drafts in flight, chained on the GPU behind the acceptance packet.

    With m drafts accepted the loop folds m + 1 tokens into the MTP block (the accepted drafts, then the bonus token if
    all stood, else the token drawn in place of the first rejected one) and drafts from the last entry. Here k + 1 entries
    are always folded, entry j being draft j if it stood and its replacement otherwise (entry k: the bonus token), and
    the draft is read from entry m. The block is causal (an entry does not see later ones, see test_unified_rows.py)
    and rows past the cache offset are never read, so the host only has to set the offset to m + 1 once it knows the
    outcome. No outcome costs a host round trip before its first draft exists. Returns the hidden state the draft was
    read from (the input of a second draft step, which the host chains after the sync: runtime._chain_deeper)."""
    model = gen_batch.model
    lang = bg._mtp_language_model(model)
    hidden = bg._head_input(model, hidden_rows)
    m = result[:1]                                               # drafts accepted: 0 .. k
    first = mx.where(m > mx.arange(k), result[1 : 1 + k], result[1 + k : 1 + 2 * k])   # draft j, or the token drawn in its place
    committed = mx.concatenate([first, result[2 * k + 1 : 2 * k + 2]]).astype(mx.uint32)
    embeds = lang.model.embed_tokens(committed.reshape(1, k + 1))
    if opts["rowfold"] and MF.eligible(lang.mtp):
        out1 = MF.fold_select(lang.mtp, embeds, hidden, shadow.mtp_cache, m)     # (1, 1, D): the entry the draft is read from
        stats["rowfold"] += 1
    else:
        out1 = mx.take(lang.mtp(embeds, hidden, cache=shadow.mtp_cache), m, axis=1)
    head = lang.lm_head
    from . import minp as FM

    if opts["compact"] and FD._eligible(lang, out1) and FD.compact_ok(head):
        vocab = int(head.weight.shape[0])
        tok, ids, accept_lp = FD.draw(head, out1.reshape(3072), sampler.min_p, sampler.temp)
        FD.state["calls"] += 1
        FM.stats["draft"] += 1
        stats["compact"] += 1
        # only a multi-draft block reads the dense row (its best log-probability); kept lazy for whoever asks
        lp_row = mx.put_along_axis(mx.full((vocab,), -float("inf"), dtype=mx.float32), ids, accept_lp.reshape(-1), axis=0)
    else:
        logits = lang._project_mtp_draft_logits(out1)
        lp_2d = bg._logprobs(logits[:, -1, :])
        vocab = lp_2d.shape[-1]
        tok, ids, accept_lp = bg._sample_draft_sparse(sampler, lp_2d, bg._sparse_top_k(sampler) or 64)
        lp_row = lp_2d.squeeze(0)
    shadow.drafts = mx.concatenate([bg._ensure_uint32(tok)])
    mx.async_eval(shadow.drafts)
    shadow.draft_lps = [lp_row]
    shadow.draft_accept_lps = bg.SparseDraftQ(mx.stack([ids]), mx.stack([accept_lp.squeeze(0)]), vocab)
    return out1, vocab


def _chain_deeper(bg, gen_batch, state, spec, depth):
    """Draft steps 2 .. depth behind an adopted first draft: the loop's own chain steps (MTP block on its own output,
    then the draw), built by the host now that the head cache offset is known. The GPU is still busy with the first
    step when these arrive."""
    from . import minp as FM

    model = gen_batch.model
    sampler = bg._resolve_draft_sampler(gen_batch, state)
    toks, lps = [spec.drafts], list(spec.draft_lps)
    ids, lqs = [spec.draft_accept_lps.ids[0]], [spec.draft_accept_lps.logq[0]]
    h, tok = spec.h1, spec.drafts
    cache = bg._chain_tail_caches(model, state.mtp_cache) or state.mtp_cache      # as the loop's chain picks it
    with _minp_draft_scope():
        for j in range(1, depth):
            if j > 1:
                mx.async_eval(tok, h)
            logits, hidden = model.mtp_forward(h, tok.reshape(1, 1), cache, return_hidden=True)
            h = hidden[:, -1:]
            lp_2d = bg._logprobs(logits[:, -1, :])
            t, i, lq = bg._sample_draft_sparse(sampler, lp_2d, bg._sparse_top_k(sampler) or 64)
            tok = bg._ensure_uint32(t)
            toks.append(tok)
            lps.append(lp_2d.squeeze(0))
            ids.append(i)
            lqs.append(lq.squeeze(0))
    drafts = mx.concatenate(toks)
    mx.async_eval(drafts)
    stats["spec_deep"] += 1
    return drafts, lps, bg.SparseDraftQ(mx.stack(ids), mx.stack(lqs), spec.vocab)


def _speculate(bg, gen_batch, state, p):
    """Build this pass's acceptance test now and chain the next drafts behind it on the GPU, so that no host round
    trip is needed before they exist: for either outcome when the model allows it (_chain_both), otherwise for the
    outcome "every draft accepted" with the loop's own code. An outcome the chain does not cover discards it and
    drafts as usual from the same random state."""
    k = int(state.drafts.shape[0])
    sampler = bg._resolve_sampler(gen_batch)
    rows = p.vr[0][0]
    combined = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
    sparse_k = bg._sparse_top_k(sampler)
    if sparse_k:
        packet = bg._stochastic_verify_tokens_sparse(
            sampler, rows, state.drafts, state.draft_accept_lps, sparse_k, normalize=True, limit=None
        )
        result = mx.concatenate([packet, mx.ones((1,), dtype=mx.int32)])
    else:
        result = bg._verify_stochastic(sampler, combined, state.drafts, state.draft_accept_lps)
    key = mx.random.state[0]                                # where the loop's own draft would start drawing
    mx.async_eval(result, key)
    p.result, p.combined = result, combined
    depth = bg._next_draft_depth(state)
    if not opts["spec"] or k < 1 or depth < 1 or not state.mtp_cache or state.head_clone:
        return
    if not opts["copyspec"] and getattr(state, "copy_drafts", False):
        # A copied window is mostly followed by another copied window, which needs no MTP drafts: the chain (and the
        # fold of up to 16 rows into the head's history that comes with it) would be thrown away.
        return
    spec = _Spec()
    spec.key, spec.hist, spec.depth, spec.k = key, state.hist_offset, depth, k
    spec.h1 = spec.vocab = None
    bg._mtp_head_trim_to(state.mtp_cache, state.hist_offset)       # what the loop does before it drafts
    spec.pre = [c.offset for c in state.mtp_cache]
    shadow = copy.copy(state)                                       # same head cache objects, own bookkeeping
    draft_sampler = bg._resolve_draft_sampler(gen_batch, shadow)
    spec.both = sparse_k == 0 and _both_ok(bg, gen_batch, state, draft_sampler)
    single = k == 1 and depth == 1
    if not single and not (spec.both and opts["deep"]):
        # One outcome only ("all accepted", the loop's own chain): with several drafts in flight or a deeper chain no
        # single outcome is likely enough to pay for a discarded chain.
        return
    try:
        if spec.both:
            minp_local = _minp_draft_scope()
            with minp_local:
                spec.h1, spec.vocab = _chain_both(bg, gen_batch, shadow, p.vr[1][:, : k + 1], result, draft_sampler, k)
            shadow.hist_offset = spec.hist + k + 1
        else:
            committed = mx.concatenate([state.drafts, result[2 * k + 1 : 2 * k + 2].astype(mx.uint32)])
            bg._chain_next_drafts(gen_batch, shadow, p.vr[1][:, : k + 1], committed, None, depth=depth)
    except Exception:
        _undo_spec(bg, state, spec)
        raise
    spec.drafts, spec.draft_lps, spec.draft_accept_lps = shadow.drafts, shadow.draft_lps, shadow.draft_accept_lps
    spec.hist_after = shadow.hist_offset
    spec.post = [c.offset for c in state.mtp_cache]
    p.spec = spec
    stats["spec"] += 1
    stats["spec_both"] += bool(spec.both)


def _chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    spec = state.__dict__.pop("_fastnano_spec", None)
    if spec is not None:
        from omlx.patches.mlx_lm_mtp import batch_generator as bg

        want = bg._next_draft_depth(state) if depth is None else -1
        if (
            depth is None
            and prev_buf is None
            and kw.get("prepared_block") is None
            and state.hist_offset == spec.hist
            # the first draft does not depend on how deep the chain goes; the single-outcome chain was built whole
            and (want == spec.depth or (spec.both and want >= 1))
            and int(committed.shape[0]) == len(spec.ids)
            and [int(t) for t in committed.tolist()] == spec.ids
        ):
            for c, off in zip(state.mtp_cache, spec.post):          # the loop trimmed the head cache before calling
                c.offset = off
            state.hist_offset = spec.hist_after
            drafts, lps, q = spec.drafts, spec.draft_lps, spec.draft_accept_lps
            if spec.both and want > 1:
                drafts, lps, q = _chain_deeper(bg, gen_batch, state, spec, want)
            state.drafts, state.draft_lps, state.draft_accept_lps = drafts, lps, q
            stats["spec_hit"] += 1
            return None
        _undo_spec(bg, state, spec)
    return _ORIG["chain"](gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)


# ------------------------------------------------------------------------------------------------------------ the cycle
def _plain_cycle(bg, gen_batch, state) -> bool:
    model = gen_batch.model
    return (
        state.chain
        and state.next_main is not None
        and state.drafts is not None
        and bg._cluster_mtp(model) is None
        and bg._drafter_for(model) is None
        and bg._dspark_host(model) is None
        and state.depth_sizer is None
    )


def _ends_in_queue(gen_batch, state) -> bool:
    """True when the tokens already queued for emission finish the request (no further cycle will run)."""
    queued = [int(t) for t, _lp, _src in state.queue]
    if gen_batch._num_tokens[0] + len(queued) >= gen_batch.max_tokens[0]:
        return True
    matcher = copy.copy(gen_batch._matchers[0])
    return any(matcher.advance(t) for t in queued)


def _prebuild(bg, gen_batch, state):
    t0 = time.perf_counter()
    live = gen_batch.prompt_cache
    marks = tuple(_mark(c) for c in live)
    forks = [_fork(c) for c in live]
    bg._set_singleton_mrope_delta(gen_batch)
    inputs = mx.concatenate([state.next_main, state.drafts])
    vr = bg._call_backbone_captured(
        gen_batch.model, inputs[None, :], forks, n_confirmed=1,
        capture_layer_ids=bg._drafter_capture_ids(gen_batch.model),
    )
    t1 = time.perf_counter()
    mx.async_eval(vr[0], vr[1])
    if TIMING:
        phase["build"] += t1 - t0
        phase["submit"] += time.perf_counter() - t1
    p = _Pending()
    p.vr, p.forks, p.marks, p.next_main, p.drafts = vr, forks, marks, state.next_main, state.drafts
    p.result = p.combined = p.spec = None
    p.ms = (time.perf_counter() - t0) * 1000
    if "chain" in _ORIG and state.chain and not bg._is_greedy(gen_batch) and bg._cluster_mtp(gen_batch.model) is None:
        try:
            _speculate(bg, gen_batch, state, p)
        except Exception:                                  # the pass itself is fine: verify it the loop's way
            opts["spec"] = False
            p.result = p.combined = p.spec = None
            logger.exception("fastnano: speculative draft chain failed; disabled")
    return p


def _cycle(gen_batch, state, **kw):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    pending = state.__dict__.pop("_fastnano_pending", None)
    if opts["depth"] and type(state.controller) is bg._DepthController:
        state.controller = _Depth(state.controller.max_depth)
    copier = state.context_copy
    if (
        copier is not None and COPY_WIDE_MATCH and copier.wide_window and copier._wide_match > COPY_WIDE_MATCH
        and _LM["ref"] is not None and bg._mtp_language_model(gen_batch.model) is _LM["ref"]()
    ):
        copier._wide_match = COPY_WIDE_MATCH
    if kw or not _plain_cycle(bg, gen_batch, state):
        if pending is not None and pending.spec is not None:
            _undo_spec(bg, state, pending.spec)
        return _ORIG["cycle"](gen_batch, state, **kw)
    sampler = bg._resolve_sampler(gen_batch)
    procs = bg._proc_list(gen_batch)
    rows = int(state.drafts.shape[0]) + 1
    # the head may be screened when no processor reads this cycle's rows; the draft head and the prebuilt pass only
    # when the request has no processors at all
    margin = head_margin(sampler, bg._live_processors(procs, rows)) if opts["head"] else None
    draft_ok = opts["draft"] and procs is None
    stats["cycles"] += 1
    stats["head_cycles"] += margin is not None
    stats["draft_cycles"] += bool(draft_ok)
    t_in = time.perf_counter()
    if TIMING and phase["_last"]:
        phase["emit"] += t_in - phase["_last"]
    with _Scope(margin, draft_ok):
        caches = gen_batch.prompt_cache
        if (
            pending is not None
            and pending.next_main is state.next_main
            and pending.drafts is state.drafts
            and procs is None
            and _same(pending.marks, tuple(_mark(c) for c in caches))
        ):
            for live, fork in zip(caches, pending.forks):
                _adopt(live, fork)
            stats["adopted"] += 1
            if pending.result is None:
                _ORIG["cycle"](gen_batch, state, verify_result=pending.vr, verify_ms=pending.ms)
            else:
                packet = pending.result.tolist()            # the cycle's one host sync
                spec = pending.spec
                accepted = int(packet[0])
                if spec is not None and not (packet[-1] and (accepted == spec.k or spec.both)):
                    _undo_spec(bg, state, spec)             # before anything else draws random numbers
                    spec = None
                host = bg._settled_verify(packet, sampler, pending.combined, state.drafts, state.draft_accept_lps)
                if spec is not None:
                    if accepted == spec.k:
                        spec.ids = [int(t) for t in packet[1 : spec.k + 1]] + [int(packet[2 * spec.k + 1])]
                    else:                                   # the accepted drafts, then the replacement of the next one
                        spec.ids = [int(t) for t in packet[1 : 1 + accepted]] + [int(packet[spec.k + 1 + accepted])]
                    if spec.both:                           # accepted + 1 entries of the k + 1 folded ones are history
                        spec.hist_after = spec.hist + accepted + 1
                        spec.post = [off + accepted + 1 for off in spec.pre]
                    state._fastnano_spec = spec
                try:
                    _ORIG["cycle"](
                        gen_batch, state, verify_result=pending.vr, verify_ms=pending.ms, stochastic_result=host
                    )
                finally:
                    left = state.__dict__.pop("_fastnano_spec", None)
                    if left is not None:                    # the loop did not draft through the chain function
                        _undo_spec(bg, state, left)
        else:
            stats["dropped"] += pending is not None
            if pending is not None and pending.spec is not None:
                _undo_spec(bg, state, pending.spec)
            _ORIG["cycle"](gen_batch, state)
        pending = None
        if TIMING:
            t_out = time.perf_counter()
            phase["wait"] += phase["_sync"] - t_in
            phase["post"] += t_out - phase["_sync"]
            phase["n"] += 1
        if (
            opts["prebuild"]
            and procs is None
            and state.next_main is not None
            and state.drafts is not None
            and int(state.drafts.shape[0]) > 0
            and state.queue
            and _forkable(gen_batch.prompt_cache)
            and not _ends_in_queue(gen_batch, state)
        ):
            try:
                state._fastnano_pending = _prebuild(bg, gen_batch, state)
                stats["prebuilt"] += 1
            except Exception:                              # the live cache is untouched: carry on without prebuilding
                opts["prebuild"] = False
                logger.exception("fastnano: prebuilding the next pass failed; disabled")
        if TIMING:
            phase["_last"] = time.perf_counter()


def _log_stats(uid, mtp_stats, finish_reason):
    _ORIG["log"](uid, mtp_stats, finish_reason)
    if stats["cycles"]:
        logger.info(
            "fastnano[%s] cycles=%d screened_head=%d screened_draft=%d prebuilt=%d adopted=%d dropped=%d "
            "spec_drafts=%d (either outcome %d, row fold %d, compact draw %d) used=%d (continued deeper %d)",
            uid, stats["cycles"], stats["head_cycles"], stats["draft_cycles"], stats["prebuilt"], stats["adopted"],
            stats["dropped"], stats["spec"], stats["spec_both"], stats["rowfold"], stats["compact"], stats["spec_hit"],
            stats["spec_deep"],
        )
    for k in stats:
        stats[k] = 0
    if TIMING and phase["n"]:
        n = phase["n"]
        logger.info(
            "fastnano[%s] ms/cycle: verify build+wait %.2f, after sync %.2f, pass build %.2f, pass submit %.2f, emit %.2f",
            uid, *(1000 * phase[k] / n for k in ("wait", "post", "build", "submit", "emit")),
        )
        for k in phase:
            phase[k] = 0 if k == "n" else 0.0


def _sampler_and_processors(self, sampling_params, request=None):
    """Requests that return log-probabilities read the whole distribution: give them a sampler of their own that
    keeps the exact head (samplers are shared between requests with equal parameters, so the shared one is not tagged)."""
    sampler, procs = _ORIG["sampler"](self, sampling_params, request)
    if getattr(sampling_params, "logprobs", False) or getattr(sampling_params, "top_logprobs", None):
        try:
            if float(getattr(sampling_params, "xtc_probability", 0.0) or 0.0) <= 0.0:
                from omlx.utils.sampling import make_sampler

                sampler = make_sampler(
                    temp=float(sampling_params.temperature), top_p=float(sampling_params.top_p),
                    min_p=float(sampling_params.min_p), top_k=int(sampling_params.top_k or 0),
                )
            sampler._fastnano_exact = True
        except Exception:
            logger.exception("fastnano: could not tag the sampler of a logprobs request; screened head disabled")
            opts["head"] = False
    return sampler, procs


def install(lm):
    """Wire the heads and the cycle wrapper. Idempotent."""
    from omlx.patches.mistral_large5 import language as L
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    FH.install(lm)
    if "mtp" in lm:
        FD.install(lm)
        MF.install(lm)
    if opts["draft_first"] and "mtp" in lm and "tail" not in _ORIG:
        # The draft step reads the hidden rows and the MTP block's own cache, never the backbone cache, so it can go to
        # the GPU before the host rolls the backbone cache back (the loop already does this for other model families).
        # Their tail-view chain attention is not built for this MTP block: keep the plain chain cache.
        _ORIG["tail"] = bg._chain_tail_caches

        def _tail(model, mtp_cache):
            lang = bg._mtp_language_model(model)
            if type(lang).__module__.startswith("omlx.patches.mistral_large5"):
                return None
            return _ORIG["tail"](model, mtp_cache)

        bg._chain_tail_caches = _tail
        lm._omlx_mtp_head_cache_only = True
    if KICKS and "verify_gdp" not in _ORIG:
        _ORIG["verify_gdp"] = L.MistralLarge5DecoderLayer._verify_gdp

        def _verify_gdp(self, streams, cache, sink):
            y = _ORIG["verify_gdp"](self, streams, cache, sink)
            if self.layer_idx in KICKS:
                mx.async_eval(y)
            return y

        L.MistralLarge5DecoderLayer._verify_gdp = _verify_gdp
    if TIMING and "settled" not in _ORIG:
        _ORIG["settled"] = bg._settled_verify

        def _settled(*a, **k):
            phase["_sync"] = time.perf_counter()
            return _ORIG["settled"](*a, **k)

        bg._settled_verify = _settled
    if COPY_ROWS > 8 and getattr(lm, "_omlx_mtp_max_verify_rows", None) is None:
        lm._omlx_mtp_max_verify_rows = min(COPY_ROWS, 16)
        _LM["ref"] = weakref.ref(lm)
        logger.info("fastnano: context-copy drafts verify %d-row windows", min(COPY_ROWS, 16))
    if os.environ.get("FASTNANO_COPY_POLICY", "") == "adaptive":
        from . import copydraft

        copydraft.install()
        logger.info("fastnano: adaptive context-copy policy (experimental)")
    if "cycle" not in _ORIG:
        _ORIG["cycle"] = bg._run_verify_cycle_chain
        bg._run_verify_cycle_chain = _cycle
        _ORIG["chain"] = bg._chain_next_drafts
        bg._chain_next_drafts = _chain
        _ORIG["log"] = bg._log_mtp_stats
        bg._log_mtp_stats = _log_stats
        try:
            from omlx import scheduler as S

            _ORIG["sampler"] = S.Scheduler._build_sampler_and_processors
            S.Scheduler._build_sampler_and_processors = _sampler_and_processors
        except Exception:                                  # in-process harnesses run without the scheduler
            logger.debug("fastnano: scheduler not patched", exc_info=True)
