#!/usr/bin/env python3
"""Per-cycle host timing of the stock loop + effect of earlier async_eval kicks in the backbone build."""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
from omlx.patches.mistral_large5 import language as L
from omlx.patches import qwen35_verify_qmm as Q

model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
T = {'build': 0.0, 'n': 0, 'cycle': 0.0, 'gap': 0.0, 'last_end': None, 'chain': 0.0}
orig_bb = bg._call_backbone_captured
def bb(*a, **k):
    t = time.perf_counter(); r = orig_bb(*a, **k); T['build'] += time.perf_counter() - t; T['n'] += 1; return r
bg._call_backbone_captured = bb
orig_cyc = bg._run_verify_cycle_chain
def cyc(*a, **k):
    t = time.perf_counter()
    if T['last_end'] is not None: T['gap'] += t - T['last_end']
    r = orig_cyc(*a, **k); T['last_end'] = time.perf_counter(); T['cycle'] += T['last_end'] - t; return r
bg._run_verify_cycle_chain = cyc
orig_chain = bg._chain_next_drafts
def chain(*a, **k):
    t = time.perf_counter(); r = orig_chain(*a, **k); T['chain'] += time.perf_counter() - t; return r
bg._chain_next_drafts = chain

KICKS = set()
orig_vg = L.MistralLarge5DecoderLayer._verify_gdp
def vg(self, streams, cache, sink):
    y = orig_vg(self, streams, cache, sink)
    if self.layer_idx in KICKS and Q._is_armed(): mx.async_eval(y)
    return y
L.MistralLarge5DecoderLayer._verify_gdp = vg

ids = {c: LB.encode(proc, LB.PROMPTS[c]) for c in ('story', 'code')}
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0)
N = int(os.environ.get('N', '500'))
variants = [('stock (kick at 8)', set()), ('kicks 0,2,4,12,16,24,32', {0, 2, 4, 12, 16, 24, 32}), ('kicks every 2', set(range(0, 40, 2))), ('kick 0', {0})]
for case in ('story', 'code'):
    for rnd in range(2):
        for name, ks in variants:
            KICKS.clear(); KICKS.update(ks)
            for k in T: T[k] = None if k == 'last_end' else 0
            cap.lines.clear()
            toks, ttft, rate = LB.generate(adapter, ids[case], N, 77 + rnd)
            n = max(T['n'], 1); line = cap.lines[-1] if cap.lines else ''
            tpc = float(line.split('tok/cycle=')[1].split()[0]) if 'tok/cycle=' in line else 0
            print(f"{case:5s} r{rnd} {name:26s}: {rate:6.1f} tok/s  cycles {n}  tok/cycle {tpc:.2f}  per cycle: total {(len(toks)-2)/rate/n*1e3:.2f} ms = in-cycle {T['cycle']/n*1e3:.2f} (backbone build {T['build']/n*1e3:.2f}, draft build {T['chain']/n*1e3:.2f}) + between cycles {T['gap']/n*1e3:.2f}", flush=True)
