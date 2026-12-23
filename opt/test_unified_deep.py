#!/usr/bin/env python3
"""Either-outcome chain with several drafts in flight / deeper chains (runtime._chain_both + _chain_deeper) against the
loop's own chain, in the real loop: at every adoption the loop's fold of the committed tokens and its chain steps are
recomputed on a cloned head cache, and each draft's proposal (candidate ids, log q) is compared with the adopted one.
usage: DEPTH=2 test_unified_deep.py MODEL [case]"""
import os, sys, math, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
rows = []; bad = {'off': 0, 'tok': 0}; seen = {}

def ref_q(logits, min_p, temp):
    a = np.array(logits.reshape(-1).astype(mx.float32))
    order = np.lexsort((np.arange(a.size), -a))[:64]
    v = a[order]; drop = v < v[0] + math.log(min_p)
    sc = np.where(drop, -np.inf, v) / temp
    mxv = sc[np.isfinite(sc)].max(); lq = sc - (mxv + np.log(np.exp(sc[np.isfinite(sc)] - mxv).sum()))
    return {int(i): float(l) for i, l in zip(order, lq) if np.isfinite(l)}

def cmp(ref, ids, logq):
    got = {int(i): float(l) for i, l in zip(np.array(ids).reshape(-1), np.array(logq).reshape(-1)) if np.isfinite(l)}
    common = set(ref) & set(got)
    tv = 0.5 * sum(abs(math.exp(ref.get(t, -np.inf)) - math.exp(got.get(t, -np.inf))) for t in set(ref) | set(got))
    return len(ref), len(got), len(common), max((abs(ref[t] - got[t]) for t in common), default=0.0), tv

o_chain = bg._chain_next_drafts            # runtime._chain
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    spec = state.__dict__.get('_fastnano_spec'); refs = None
    hist = state.hist_offset; n = int(committed.shape[0])
    if spec is not None and spec.both and committed.tolist() == spec.ids:
        mdl = gen_batch.model; lang = bg._mtp_language_model(mdl)
        sampler = bg._resolve_draft_sampler(gen_batch, state)
        clone = bg._clone_mtp_head_cache(state.mtp_cache)
        for c in clone: assert c.offset == state.hist_offset, (c.offset, state.hist_offset)
        hr = bg._head_input(mdl, hidden_rows)
        want = bg._next_draft_depth(state)
        with RT._Scope(RT.current('margin'), RT.current('draft', False)):
            out = lang.mtp(lang.model.embed_tokens(committed.reshape(1, n)), hr, cache=clone)
            h = out[:, -1:, :]
            refs = [(h, clone, sampler, want, lang)]
    out = o_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    if refs is not None:
        h, clone, sampler, want, lang = refs[0]
        q = state.draft_accept_lps; drafts = state.drafts; mx.eval(drafts, q.ids, q.logq)
        d = [int(t) for t in drafts.tolist()]
        bad['tok'] += int(len(d) != want)
        for j in range(len(d)):
            with RT._Scope(RT.current('margin'), RT.current('draft', False)):
                logits = lang._project_mtp_draft_logits(h)
                r = ref_q(logits, float(sampler.min_p), float(sampler.temp))
                rows.append((spec.k, n - 1, j) + cmp(r, q.ids[j], q.logq[j]) + (int(d[j] in r),))
                if j + 1 < len(d):
                    h = lang.mtp(lang.model.embed_tokens(mx.array([[d[j]]], dtype=mx.uint32)), h, cache=clone)[:, -1:, :]
        bad['off'] += int(state.hist_offset != hist + n or any(c.offset != hist + n + len(d) - 1 for c in state.mtp_cache))
        seen[(spec.k, n - 1)] = seen.get((spec.k, n - 1), 0) + 1
    return out
bg._chain_next_drafts = chain
case = sys.argv[2] if len(sys.argv) > 2 else 'story'
ids = LB.encode(proc, LB.PROMPTS[case]); D = int(os.environ.get('DEPTH', 2))
if os.environ.get('ADAPTIVE', '0') != '1':
    lm._omlx_mtp_depth = D; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = D
toks, ttft, rate = LB.generate(adapter, ids, int(os.environ.get('N', 400)), 1234)
r = np.array(rows, dtype=np.float64)
print(f'{case}: {len(toks)} tokens; adopted either-outcome chains by (drafts in flight, accepted): {dict(sorted(seen.items()))}; wrong offsets {bad["off"]}, wrong draft count {bad["tok"]}')
for k in sorted({int(x) for x in r[:, 0]}):
    for m in sorted({int(x) for x in r[r[:, 0] == k][:, 1]}):
        for j in sorted({int(x) for x in r[:, 2]}):
            s = r[(r[:, 0] == k) & (r[:, 1] == m) & (r[:, 2] == j)]
            if len(s):
                print(f'   k={k} accepted={m} draft {j + 1}: {len(s):4d} chains; candidates kept {s[:,3].mean():.1f} (loop) / {s[:,4].mean():.1f} (adopted), in common {s[:,5].mean():.1f}; '
                      f'max |d log q| median {np.median(s[:,6]):.2e} p99 {np.percentile(s[:,6], 99):.2e} max {s[:,6].max():.3f}; TV mean {s[:,7].mean():.2e} max {s[:,7].max():.4f}; draft token outside the loop\'s candidates {int((s[:,8] == 0).sum())}')
if cap.lines: print('  ', cap.lines[-1][:300])
