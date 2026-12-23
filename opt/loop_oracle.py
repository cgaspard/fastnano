#!/usr/bin/env python3
"""Upper bound for loop restructuring: replay a recorded generation with the host never waiting on the GPU."""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg

model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
if os.environ.get('OVERLAY', '0') == '1':
    from fastnano import overlay
    overlay.install(lm, verbose=False)
MODE = {'m': 'off', 'rec': [], 'i': 0, 'lazy': []}
orig_settled = bg._settled_verify
def settled(host, *a, **k):
    out = orig_settled(host, *a, **k)
    if MODE['m'] == 'record': MODE['rec'].append(list(out))
    return out
bg._settled_verify = settled
orig_cyc = bg._run_verify_cycle_chain
def cyc(gen_batch, state, **kw):
    if MODE['m'] != 'replay' or kw or MODE['i'] >= len(MODE['rec']):
        return orig_cyc(gen_batch, state, **kw)
    k = int(state.drafts.shape[0])
    packet = MODE['rec'][MODE['i']]; MODE['i'] += 1
    if k == 0 or len(packet) != 2 * k + 2:
        raise RuntimeError(f'replay mismatch: k={k} packet={len(packet)}')
    sampler = bg._resolve_sampler(gen_batch)
    inputs = mx.concatenate([state.next_main, state.drafts])
    vr = bg._call_backbone_captured(gen_batch.model, inputs[None, :], gen_batch.prompt_cache, n_confirmed=1, capture_layer_ids=bg._drafter_capture_ids(gen_batch.model))
    rows = vr[0][0]
    combined_lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
    result = bg._verify_stochastic(sampler, combined_lp, state.drafts, state.draft_accept_lps)
    mx.async_eval(result)
    MODE['lazy'].append(result)
    return orig_cyc(gen_batch, state, verify_result=vr, stochastic_result=packet)
bg._run_verify_cycle_chain = cyc

ids = {c: LB.encode(proc, LB.PROMPTS[c]) for c in ('story', 'code')}
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0)
N = int(os.environ.get('N', '500'))
for case in ('story', 'code'):
    for rnd in range(2):
        seed = 77 + rnd
        MODE.update(m='record', rec=[], i=0, lazy=[]); cap.lines.clear()
        toks, ttft, rate = LB.generate(adapter, ids[case], N, seed)
        line = cap.lines[-1] if cap.lines else ''; ncyc = len(MODE['rec'])
        rec = MODE['rec']
        MODE.update(m='replay', i=0, lazy=[])
        t0 = time.perf_counter()
        toks2, ttft2, rate2 = LB.generate(adapter, ids[case], N, seed)
        mx.eval(*MODE['lazy'][-3:])
        MODE['m'] = 'off'
        # check the replay computed the same packets
        same = sum(1 for a, b in zip(rec, MODE['lazy']) if a == b.tolist()[:len(a)])
        n2 = MODE['i']
        print(f"{case:5s} r{rnd}: stock loop {rate:6.1f} tok/s, {ncyc} cycles, {(len(toks)-2)/rate/ncyc*1e3:.2f} ms/cycle | no-wait replay {rate2:6.1f} tok/s, {(len(toks2)-2)/rate2/max(n2,1)*1e3:.2f} ms/cycle | same tokens {toks == toks2}, packets identical {same}/{n2}", flush=True)
