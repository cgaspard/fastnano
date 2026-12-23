#!/usr/bin/env python3
"""Split the draft chain's time (idle GPU, real loop): host graph build, GPU evaluation, and the fixed eval round trip;
plus the MTP block forward alone.  usage: chain_time.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT, draft as FD
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
RT.opts['spec'] = False                     # every draft chain goes through the loop's own call
LO, HI = 20, 140; N = {'chain': 0, 'fwd': 0}; T = {'build': [], 'gpu': [], 'fixed': [], 'rows': [], 'fwd': [], 'fwd_build': [], 'proj': []}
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
TIMED = {'on': False}
orig_fwd = type(lm).mtp_forward if hasattr(type(lm), 'mtp_forward') else None
host = lm if orig_fwd is not None else model
orig_fwd_b = host.mtp_forward
def fwd(*a, **k):
    if not TIMED['on']: return orig_fwd_b(*a, **k)
    t0 = time.perf_counter(); out = orig_fwd_b(*a, **k); t1 = time.perf_counter()
    mx.eval(*[o for o in (out if isinstance(out, tuple) else (out,)) if isinstance(o, mx.array)]); t2 = time.perf_counter()
    T['fwd_build'].append(t1 - t0); T['fwd'].append(t2 - t1)
    return out
try:
    host.mtp_forward = fwd
except Exception as e:
    print('cannot wrap mtp_forward:', e)
orig_chain = bg._chain_next_drafts
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    N['chain'] += 1
    if not (LO <= N['chain'] < HI): return orig_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    mx.eval(hidden_rows, committed, *leaves(state.mtp_cache)); mx.synchronize()
    TIMED['on'] = (N['chain'] % 2 == 0)       # every other chain also times the MTP forward on its own (adds a sync)
    t0 = time.perf_counter()
    out = orig_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    t1 = time.perf_counter()
    mx.eval(state.drafts, *arrs(state.draft_accept_lps)); t2 = time.perf_counter()
    z = state.drafts.astype(mx.float32) + 1.0; mx.eval(z); t3 = time.perf_counter()
    if not TIMED['on']:
        T['build'].append(t1 - t0); T['gpu'].append(t2 - t1)
    T['fixed'].append(t3 - t2); T['rows'].append(int(committed.shape[0]))
    TIMED['on'] = False
    return out
bg._chain_next_drafts = chain
ids = LB.encode(proc, LB.PROMPTS['story'])
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
toks, ttft, rate = LB.generate(adapter, ids, 300, 5)
med = lambda a: float(np.median(a)) * 1e6 if len(a) else float('nan')
print(f'draft chain at depth 1 (n={len(T["build"])}): host build {med(T["build"]):5.0f} us, GPU eval incl. round trip {med(T["gpu"]):5.0f} us, trivial eval round trip {med(T["fixed"]):4.0f} us (min {min(T["fixed"])*1e6:.0f})')
print(f'MTP forward alone (n={len(T["fwd"])}): host build {med(T["fwd_build"]):5.0f} us, GPU eval incl. round trip {med(T["fwd"]):5.0f} us; committed rows seen: {sorted(set(T["rows"]))}')
