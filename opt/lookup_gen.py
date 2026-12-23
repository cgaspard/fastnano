#!/usr/bin/env python3
"""Generate token trajectories for the lookup-draft simulation: prompt ids + sampled ids, with the MTP loop's own rate.
usage: lookup_gen.py MODEL out.npz"""
import os, re, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
import logging
logging.getLogger('fastnano').addHandler(cap); logging.getLogger('fastnano').setLevel(logging.INFO)
lm._omlx_mtp_depth = 3; lm._omlx_mtp_depth_fixed = False
from copy_cases import CASES
only = os.environ.get('ONLY', '').split(',') if os.environ.get('ONLY') else list(CASES)
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0)
data = {}
for name in only:
    text, n = CASES[name]; ids = LB.encode(proc, text); cap.lines.clear()
    stamps = []
    toks, ttft, rate = LB.generate(adapter, ids, n, 1234, on_token=lambda r: stamps.append(time.perf_counter()))
    line = next((l for l in cap.lines if 'cycles=' in l and 'tok/cycle' in l), '')
    m = re.search(r'tokens=(\d+) cycles=(\d+)', line); cyc = int(m.group(2)) if m else 0
    data[name + '_prompt'] = np.array(ids, dtype=np.int64); data[name + '_out'] = np.array(toks, dtype=np.int64); data[name + '_rate'] = np.array([rate, cyc]); data[name + '_t'] = np.array(stamps) - stamps[0]
    tok = getattr(proc, 'tokenizer', proc)
    print(f'{name:12s} prompt {len(ids):6d} tok, generated {len(toks):5d} at {rate:6.1f} tok/s in {cyc} cycles ({len(toks)/max(cyc,1):.2f} tok/cycle) | tail: {tok.decode(toks[-40:])!r}'[:330], flush=True)
np.savez_compressed(sys.argv[2], **data)
