#!/usr/bin/env python3
"""Time the non-backbone parts of a cycle on an otherwise idle GPU in the real fastnano loop: for a window of cycles the
inputs of the draft chain / verify step are evaluated first, then the step itself is timed (host build + GPU, and GPU only
for the verify packet).  usage: cycle_time.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT, draft as FD
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
LO, HI = 20, 120; N = {'chain': 0, 'verify': 0}; T = {'chain': [], 'verify_gpu': [], 'verify_build': []}
def arrs(acc):
    return [getattr(acc, n) for n in ('ids', 'logq') if isinstance(getattr(acc, n, None), mx.array)] if not isinstance(acc, list) else list(acc)
def leaves(x):
    out = []
    def walk(v):
        if isinstance(v, mx.array): out.append(v)
        elif isinstance(v, (list, tuple)): [walk(i) for i in v]
        elif isinstance(v, dict): [walk(i) for i in v.values()]
        elif hasattr(v, 'state'):
            try: walk(v.state)
            except Exception: pass
        elif hasattr(v, '__dict__'): [walk(i) for i in vars(v).values() if isinstance(i, (mx.array, list, tuple, dict))]
    walk(x); return out
orig_chain = bg._chain_next_drafts
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    N['chain'] += 1
    if not (LO <= N['chain'] < HI): return orig_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    mx.eval(hidden_rows, committed, *leaves(state.mtp_cache)); mx.synchronize()
    t0 = time.perf_counter()
    out = orig_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    mx.eval(state.drafts, *arrs(state.draft_accept_lps)); T['chain'].append((time.perf_counter() - t0, int(state.drafts.shape[0]), int(committed.shape[0])))
    return out
bg._chain_next_drafts = chain
orig_verify = bg._verify_stochastic
def verify(sampler, combined_lp, drafts, draft_accept_lps):
    N['verify'] += 1
    if not (LO <= N['verify'] < HI): return orig_verify(sampler, combined_lp, drafts, draft_accept_lps)
    mx.eval(combined_lp, drafts, *arrs(draft_accept_lps)); mx.synchronize()
    t0 = time.perf_counter(); out = orig_verify(sampler, combined_lp, drafts, draft_accept_lps); t1 = time.perf_counter()
    mx.eval(out); t2 = time.perf_counter()
    T['verify_build'].append(t1 - t0); T['verify_gpu'].append((t2 - t1, int(drafts.shape[0])))
    return out
bg._verify_stochastic = verify
ids = LB.encode(proc, LB.PROMPTS['story'])
for depth in (1, 2):
    lm._omlx_mtp_depth = depth; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = depth
    for topk, comp in ((True, True), (True, False), (False, False)):
        minp.state['topk'] = FD.state['topk'] = topk; minp.state['compile'] = comp
        N.update(chain=0, verify=0); [v.clear() for v in T.values()]
        toks, ttft, rate = LB.generate(adapter, ids, 260, 5)
        ch = {}
        for dt, nd, nc in T['chain']: ch.setdefault(nd, []).append(dt)
        vg = {}
        for dt, nd in T['verify_gpu']: vg.setdefault(nd, []).append(dt)
        med = lambda a: float(np.median(a)) * 1e6
        print(f'depth {depth}, top-64 {"on " if topk else "off"}, compiled {"on " if comp else "off"}: ' + '; '.join(f'draft chain of {k}: {med(v):6.0f} us (min {min(v)*1e6:5.0f}, n={len(v)})' for k, v in sorted(ch.items()))
              + ' | ' + '; '.join(f'verify of {k} drafts: eval {med(v):5.0f} us (min {min(v)*1e6:4.0f})' for k, v in sorted(vg.items())) + f' | verify graph build {med(T["verify_build"]):4.0f} us', flush=True)
minp.state['topk'] = FD.state['topk'] = True; minp.state['compile'] = True
