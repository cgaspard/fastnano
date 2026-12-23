#!/usr/bin/env python3
"""Host latency after the cycle's sync in the real fastnano loop: time from the packet arriving to (a) the draft chain
being handed to the GPU (cycles where the speculative chain was not usable) and (b) the first layers of the next pass
being handed to the GPU.  usage: host_gap.py MODEL [case]"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
from omlx.patches.mistral_large5 import language as L
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
ev = {'sync': None, 'hit': None}; rows = []
o_settled = bg._settled_verify
def settled(*a, **k):
    ev['sync'] = time.perf_counter(); ev['chain'] = ev['kick'] = None; ev['hit'] = None; ev['acc'] = int(a[0][0])
    return o_settled(*a, **k)
bg._settled_verify = settled
o_chain = bg._chain_next_drafts            # this is runtime._chain
def chain(gen_batch, state, *a, **k):
    had = getattr(state, '_fastnano_spec', None) is not None
    before = RT.stats['spec_hit']
    out = o_chain(gen_batch, state, *a, **k)
    if ev['sync'] is not None and ev['chain'] is None:
        ev['chain'] = time.perf_counter(); ev['hit'] = RT.stats['spec_hit'] > before
    return out
bg._chain_next_drafts = chain
o_vg = L.MistralLarge5DecoderLayer._verify_gdp      # runtime's wrapper (kicks at layer 1)
def vg(self, streams, cache, sink):
    y = o_vg(self, streams, cache, sink)
    if self.layer_idx == 1 and ev['sync'] is not None and ev['kick'] is None:
        ev['kick'] = time.perf_counter()
        rows.append((ev['hit'], ev['chain'] - ev['sync'] if ev['chain'] else None, ev['kick'] - ev['sync'], ev.get('acc')))
        ev['sync'] = None
    return y
L.MistralLarge5DecoderLayer._verify_gdp = vg
case = sys.argv[2] if len(sys.argv) > 2 else 'story'
ids = LB.encode(proc, LB.PROMPTS[case])
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
for rep in range(2):
    rows.clear(); toks, ttft, rate = LB.generate(adapter, ids, 400, 1234)
    med = lambda a: float(np.median(a)) * 1e6 if len(a) else float('nan')
    for tag, acc in (('draft accepted', 1), ('draft rejected', 0)):
        r = [x for x in rows[10:] if x[0] is True and x[3] == acc]
        print(f'{case} rep{rep} {rate:.1f} tok/s | chain adopted, {tag}: {len(r)} cycles; sync -> chain call returned {med([x[1] for x in r if x[1] is not None]):5.0f} us; sync -> first pass kick median {med([x[2] for x in r]):5.0f} us, p90 {float(np.quantile([x[2] for x in r], .9))*1e6:5.0f} us', flush=True)
    r = [x for x in rows[10:] if x[0] is not True]
    print(f'{case} rep{rep} | chain not adopted: {len(r)} cycles; sync -> first pass kick {med([x[2] for x in r]):5.0f} us', flush=True)
