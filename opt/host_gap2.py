#!/usr/bin/env python3
"""Depth-2 cycles: host latency from the sync to the first GPU submission of the draft chain, to the chain call
returning and to the first kick of the next pass, by number of accepted drafts.  usage: host_gap2.py MODEL [case]"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
from omlx.patches.mistral_large5 import language as L
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
ev = {'sync': None}; rows = []
o_settled = bg._settled_verify
def settled(*a, **k):
    ev.update(sync=time.perf_counter(), first=None, chain=None, kick=None, acc=int(a[0][0]), k=int(a[3].shape[0]))
    return o_settled(*a, **k)
bg._settled_verify = settled
o_u32 = bg._ensure_uint32
def u32(t):
    if ev['sync'] is not None and ev.get('first') is None and ev.get('inchain'): ev['first'] = time.perf_counter()
    return o_u32(t)
bg._ensure_uint32 = u32
o_chain = bg._chain_next_drafts
def chain(gen_batch, state, *a, **k):
    ev['inchain'] = True
    try: return o_chain(gen_batch, state, *a, **k)
    finally:
        ev['inchain'] = False
        if ev['sync'] is not None and ev['chain'] is None: ev['chain'] = time.perf_counter()
bg._chain_next_drafts = chain
o_vg = L.MistralLarge5DecoderLayer._verify_gdp
def vg(self, streams, cache, sink):
    y = o_vg(self, streams, cache, sink)
    if self.layer_idx == 1 and ev['sync'] is not None and ev['kick'] is None:
        ev['kick'] = time.perf_counter(); s = ev['sync']
        rows.append((ev['k'], ev['acc'], (ev['first'] - s) if ev['first'] else None, (ev['chain'] - s) if ev['chain'] else None, ev['kick'] - s))
        ev['sync'] = None
    return y
L.MistralLarge5DecoderLayer._verify_gdp = vg
case = sys.argv[2] if len(sys.argv) > 2 else 'code'
ids = LB.encode(proc, LB.PROMPTS[case]); D = int(os.environ.get('DEPTH', 2))
lm._omlx_mtp_depth = D; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = D
med = lambda a: float(np.median(a)) * 1e6 if len(a) else float('nan')
for rep in range(2):
    rows.clear(); toks, ttft, rate = LB.generate(adapter, ids, 500, 1234)
    for k in sorted({r[0] for r in rows}):
        for acc in range(k + 1):
            r = [x for x in rows[8:] if x[0] == k and x[1] == acc]
            if r: print(f'{case} rep{rep} {rate:.1f} tok/s | {k} drafts in flight, {acc} accepted: {len(r):3d} cycles; sync -> first draft step built {med([x[2] for x in r if x[2]]):5.0f} us; -> chain call returned {med([x[3] for x in r if x[3]]):5.0f} us; -> first pass kick {med([x[4] for x in r]):5.0f} us', flush=True)
