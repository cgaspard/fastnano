#!/usr/bin/env python3
"""Where does the host spend the time between the cycle's sync and the next pass kick? cProfile around oMLX's
cycle (post-sync bookkeeping) and around the next pass build, in the real loop.  usage: post_profile.py MODEL [case]"""
import os, sys, time, cProfile, pstats, io, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
case = sys.argv[2] if len(sys.argv) > 2 else 'story'
prof_cycle = cProfile.Profile(); prof_settle = cProfile.Profile(); T = {'cycle': 0.0, 'settle': 0.0, 'n': 0, 'prebuild': 0.0, 'kick': 0.0, 'spec': 0.0}
orig_cycle = RT._ORIG['cycle']
def cyc(gen_batch, state, **kw):
    if 'stochastic_result' in kw:
        t0 = time.perf_counter(); r = prof_cycle.runcall(orig_cycle, gen_batch, state, **kw); T['cycle'] += time.perf_counter() - t0; T['n'] += 1; return r
    return orig_cycle(gen_batch, state, **kw)
RT._ORIG['cycle'] = cyc
orig_settle = bg._settled_verify
def settle(*a, **k):
    t0 = time.perf_counter(); r = prof_settle.runcall(orig_settle, *a, **k); T['settle'] += time.perf_counter() - t0; return r
bg._settled_verify = settle
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
ids = LB.encode(proc, LB.PROMPTS[case])
LB.generate(adapter, ids, 60, 3)                       # warm
prof_cycle.clear(); prof_settle.clear(); T.update(cycle=0.0, settle=0.0, n=0)
toks, ttft, rate = LB.generate(adapter, ids, 400, 1234)
n = T['n']; print(f'{case}: {len(toks)} tokens, {rate:.1f} tok/s (profiled); cycles with a packet {n}; per cycle: _settled_verify {T["settle"]/n*1e6:.0f} us, vendor cycle after the sync {T["cycle"]/n*1e6:.0f} us (profiler overhead included)')
for name, pr in (('vendor cycle', prof_cycle), ('_settled_verify', prof_settle)):
    s = io.StringIO(); ps = pstats.Stats(pr, stream=s); ps.strip_dirs().sort_stats('cumulative').print_stats(30)
    lines = [l for l in s.getvalue().splitlines() if l.strip()]
    print(f'--- {name}: top by cumulative time (totals over {n} cycles)'); print('\n'.join(l[:190] for l in lines[3:36]))
