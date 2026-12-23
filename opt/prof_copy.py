#!/usr/bin/env python3
"""Host profile of a copy-heavy generation (in-process): where the loop's host time and blocking calls go.
usage: prof_copy.py MODEL case"""
import os, sys, cProfile, pstats, io, numpy as np, mlx.core as mx
import loop_bench as LB
from copy_cases import CASES
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
lm._omlx_mtp_depth = 3; lm._omlx_mtp_depth_fixed = False
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0)
text, n = CASES[sys.argv[2]]; ids = LB.encode(proc, text)
LB.generate(adapter, ids, 300, 1)                     # warm every kernel shape
pr = cProfile.Profile(); pr.enable()
toks, ttft, rate = LB.generate(adapter, ids, int(os.environ.get('N', n)), 1234)
pr.disable()
print(f'{len(toks)} tokens at {rate:.1f} tok/s (profiled)')
s = io.StringIO(); st = pstats.Stats(pr, stream=s); st.sort_stats('tottime').print_stats(22); print(s.getvalue()[:5200])
s = io.StringIO(); st = pstats.Stats(pr, stream=s); st.sort_stats('cumulative').print_stats(45); print(s.getvalue()[:9000])
