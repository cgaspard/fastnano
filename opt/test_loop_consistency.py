#!/usr/bin/env python3
"""End-to-end consistency of the generation loop: every distribution the loop verified a token against (each row of each
verify pass, after whatever cache rollbacks came before) is recomputed by a plain teacher-forced pass over the final
token sequence, and the two min-p distributions are compared. A cache that is not rolled back correctly after a partly
accepted verify block shows up as a large distance on the next cycle.

  WIDE=16 N=2600 test_loop_consistency.py MODEL case [case...]     (WIDE=0: oMLX's 8-row copy windows)
"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from copy_cases import CASES
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.utils.sampling import make_sampler
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
lm._omlx_mtp_depth = 3; lm._omlx_mtp_depth_fixed = False
WIDE = int(os.environ.get('WIDE', '16'))
if WIDE: lm._omlx_mtp_max_verify_rows = WIDE
sampler = make_sampler(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
rec = []
orig = bg._settled_verify
def settled(host, smp, combined, drafts, q):
    out = orig(host, smp, combined, drafts, q)
    k = int(drafts.shape[0])
    ids, logp, exact = minp.support(combined[:k + 1], smp); mx.eval(ids, logp, drafts)
    rec.append((k, int(out[0]), np.array(ids), np.array(logp), np.array(drafts).astype(np.int64), [int(t) for t in out], type(q) is bg.SparseDraftQ and int(q.ids.shape[-1]) == 1, cur['base']))
    return out
bg._settled_verify = settled
cur = {'base': 0}
FORCE = float(os.environ.get('FORCE', '0'))           # stress: also propose 15-token windows from a 2-token match (mostly wrong after a few tokens)
if FORCE > 0:
    _rng = np.random.RandomState(0); _cc = bg._context_copy_drafts
    def forced(gen_batch, state, committed_ids, block=None):
        copied = _cc(gen_batch, state, committed_ids, block)
        if copied or state.context_copy is None or _rng.rand() >= FORCE: return copied
        ids = state.context_copy._ids; n = len(ids)
        room = gen_batch.max_tokens[0] - gen_batch._num_tokens[0] - len(committed_ids) - 1
        take = min(15, room)
        if n < 40 or take < 2: return copied
        for e in range(n - 2, 2, -1):                 # most recent earlier occurrence of the last two tokens
            if ids[e] == ids[-1] and ids[e - 1] == ids[-2]:
                out = ids[e + 1:e + 1 + take]
                return out if len(out) >= 2 else copied
        return copied
    bg._context_copy_drafts = forced
_cyc = bg._run_verify_cycle_chain
def cycle(gen_batch, state, **kw):
    cur['base'] = int(gen_batch._num_tokens[0]) + len(state.queue)      # generated tokens committed so far = the index row 0 predicts
    return _cyc(gen_batch, state, **kw)
bg._run_verify_cycle_chain = cycle
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0, sampler=sampler)
def dist(ids, logp):
    keep = np.isfinite(logp); return dict(zip(ids[keep].tolist(), np.exp(logp[keep].astype(np.float64)).tolist()))
for case in sys.argv[2:]:
    text, n = CASES[case]; n = int(os.environ.get('N', n)); prompt = LB.encode(proc, text); rec.clear()
    toks, ttft, rate = LB.generate(adapter, prompt, n, int(os.environ.get('SEED', 1234)), sampler=sampler)
    cycles = list(rec); P = len(prompt); N = len(toks)
    print(f'{case}: {N} tokens at {rate:.1f} tok/s in {len(cycles)} cycles; verify rows cap {bg._max_verify_rows(adapter)}; copy windows by drafts: '
          + str({k: sum(1 for c in cycles if c[6] and c[0] == k) for k in sorted({c[0] for c in cycles if c[6]})}), flush=True)
    # where each cycle sits in the generated sequence
    rows = []                                             # (generated index predicted, cycle no, row)
    bad_book = 0
    for ci, (k, m, ids, logp, d, packet, copy, base) in enumerate(cycles):
        if base + m > N: break
        if d[:m].tolist() != toks[base:base + m]: bad_book += 1
        for j in range(min(m, k) + 1):
            if base + j < N: rows.append((base + j, ci, j))
    print(f'  bookkeeping: {bad_book} cycles whose accepted drafts differ from the emitted tokens (must be 0); {len(rows)} verified rows cover {len({r[0] for r in rows})} of {N - 1} positions')
    # reference: plain teacher-forced pass, fresh cache, chunks of 256 tokens
    full = prompt + toks; cache = lm.make_cache(); ref = {}
    need = {r[0] for r in rows}
    for a in range(0, len(full), 256):
        out = lm(mx.array([full[a:a + 256]]), cache=cache).logits[0]
        pos = [p for p in range(a, min(a + 256, len(full))) if (p - P + 1) in need]      # logits at p predict full[p + 1] = toks[p - P + 1]
        if pos:
            ids, logp, _ = minp.support(out[mx.array([p - a for p in pos])].astype(mx.float32), sampler); mx.eval(ids, logp)
            ids, logp = np.array(ids), np.array(logp)
            for i, p in enumerate(pos): ref[p - P + 1] = dist(ids[i], logp[i])
        else: mx.eval(out)
        mx.eval([c.state for c in cache])
    del cache; mx.clear_cache()
    res = []
    for g, ci, j in rows:
        k, m, ids, logp, d, packet, copy, _base = cycles[ci]
        a = dist(ids[j], logp[j]); b = ref[g]
        tv = 0.5 * sum(abs(a.get(t, 0.0) - b.get(t, 0.0)) for t in set(a) | set(b))
        top = max(a, key=a.get) == max(b, key=b.get)
        prev = cycles[ci - 1] if ci else None
        after_partial = prev is not None and prev[1] < prev[0]
        after_wide = prev is not None and prev[6] and prev[0] > 7 and prev[1] < prev[0]
        kind = ('wide copy' if copy and k > 7 else 'copy' if copy else 'mtp') + (' after a partial accept' if after_partial and j == 0 else '')
        if after_wide: kind = 'ANY CYCLE AFTER A PARTLY ACCEPTED WIDE COPY' + (' (first row)' if j == 0 else ' (later rows)')
        res.append((kind, tv, top, k, j))
    pw = [(c[0], c[1]) for c in cycles if c[6] and c[0] > 7 and c[1] < c[0]]
    print(f'  partly accepted wide copies: {len(pw)} (drafts, accepted): {pw[:24]}')
    kinds = sorted({r[0] for r in res})
    print('  distance between the distribution the loop used and the teacher-forced one (total variation), by kind of cycle:')
    for kind in kinds + ['ALL']:
        v = np.array([r[1] for r in res if kind in ('ALL', r[0])]); t = np.array([r[2] for r in res if kind in ('ALL', r[0])])
        print(f'    {kind:58s} rows {len(v):5d}  TV mean {v.mean():.5f}  median {np.median(v):.5f}  p99 {np.quantile(v, .99):.4f}  max {v.max():.4f}  same top-1 {100 * t.mean():6.2f}%')
    worst = sorted(res, key=lambda r: -r[1])[:5]
    print('    worst rows (kind, TV, drafts in the cycle, row): ' + '; '.join(f'{w[0]} {w[1]:.3f} k={w[3]} row {w[4]}' for w in worst), flush=True)
