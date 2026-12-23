#!/usr/bin/env python3
"""Either-outcome draft chain (runtime._chain_both) against the loop's own chain, in the real loop: whenever a rejected
draft's chain is adopted, the loop's one-entry fold is recomputed on a cloned head cache and its draft log-probabilities
are compared with the adopted ones; the head cache offsets are checked too.  usage: test_unified_chain.py MODEL [case]"""
import os, sys, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
res = {'rej': [], 'acc': 0, 'bad_off': 0}
o_chain = bg._chain_next_drafts            # runtime._chain
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    spec = state.__dict__.get('_fastnano_spec')
    ref = None
    if spec is not None and spec.both and len(spec.ids) == 1 and int(committed.shape[0]) == 1 and committed.tolist() == spec.ids:
        mdl = gen_batch.model; lang = bg._mtp_language_model(mdl)
        clone = bg._clone_mtp_head_cache(state.mtp_cache)
        for c in clone: assert c.offset == state.hist_offset, (c.offset, state.hist_offset)
        hr = bg._head_input(mdl, hidden_rows)
        with RT._Scope(RT.current('margin'), RT.current('draft', False)):
            out = lang.mtp(lang.model.embed_tokens(committed.reshape(1, 1)), hr, cache=clone)
            ref = bg._logprobs(lang._project_mtp_draft_logits(out[:, -1:, :])[:, -1, :])[0]
    elif spec is not None and len(spec.ids) == 2: res['acc'] += 1
    hist = state.hist_offset
    out = o_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    if ref is not None:
        got = state.draft_lps[0]; mx.eval(ref, got)
        a, b = np.array(ref), np.array(got); fa, fb = np.isfinite(a), np.isfinite(b)
        both = fa & fb
        pa, pb = np.exp(a[fa]).sum(), np.exp(b[fb]).sum()
        tv = 0.5 * (np.abs(np.where(fa, np.exp(a), 0) - np.where(fb, np.exp(b), 0)).sum())
        res['rej'].append((int(fa.sum()), int(fb.sum()), int(both.sum()), float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0, int(a.argmax() == b.argmax()), float(tv)))
        res['bad_off'] += int(state.hist_offset != hist + 1 or any(c.offset != hist + 1 for c in state.mtp_cache))
    return out
bg._chain_next_drafts = chain
case = sys.argv[2] if len(sys.argv) > 2 else 'story'
ids = LB.encode(proc, LB.PROMPTS[case])
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
toks, ttft, rate = LB.generate(adapter, ids, int(os.environ.get('N', 500)), 1234)
r = np.array(res['rej'], dtype=np.float64)
print(f'{case}: {len(toks)} tokens; adopted chains: {res["acc"]} after an accepted draft, {len(r)} after a rejected one; wrong offsets {res["bad_off"]}')
print(f'   rejected-draft chains vs the loop\'s one-entry fold: candidates {r[:,0].mean():.0f} / {r[:,1].mean():.0f}, in common {r[:,2].mean():.1f}; max |dlogp| on common candidates: median {np.median(r[:,3]):.4f}, max {r[:,3].max():.4f}; same top token {int(r[:,4].sum())}/{len(r)}; total variation: mean {r[:,5].mean():.5f}, max {r[:,5].max():.5f}')
