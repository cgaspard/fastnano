#!/usr/bin/env python3
"""GPU-bound A/B of cycle variants: record one stock generation, then replay the same trajectory (host never waits on
the GPU) under each configuration. Same tokens, same cycle shapes, so differences are pure GPU work per cycle."""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
from omlx.patches.mistral_large5 import language as L
from omlx.patches import qwen35_verify_qmm as Q
from fastnano import overlay, head as FH, draft as FD, minp as FM

model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
overlay.install(lm, verbose=True); overlay.set_enabled(lm, sparse_w2=False)
FH.install(lm); FD.install(lm); FD.state['enabled'] = False
FM.install(verify=True, draft=False); FM_VERIFY = bg._verify_stochastic; STOCK_VERIFY = FM._ORIG['_verify_stochastic']; bg._verify_stochastic = STOCK_VERIFY
CFG = {'h1': False, 'kicks': set(), 'nodraft': False, 'noverify': False, 'plain': False}
orig_chain = bg._chain_next_drafts
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    if not (CFG['nodraft'] and MODE['m'] == 'replay' and MODE['i'] < len(MODE['rec'])):
        return orig_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    nxt = MODE['rec'][MODE['i']]; k = (len(nxt) - 2) // 2          # the next cycle's recorded drafts, no MTP head at all
    state.hist_offset += int(committed.shape[0])
    state.drafts = mx.array(nxt[1:k + 1], dtype=mx.uint32)
    state.draft_lps = []; state.draft_accept_lps = [ZERO_LP] * k
bg._chain_next_drafts = chain
orig_arm = bg._set_verify_qmm_armed
def arm(flag, **kw):
    return orig_arm(False if CFG['plain'] else flag, **kw)
bg._set_verify_qmm_armed = arm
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
    k = int(state.drafts.shape[0]); packet = MODE['rec'][MODE['i']]; MODE['i'] += 1
    if k == 0 or len(packet) != 2 * k + 2: raise RuntimeError(f'replay mismatch: k={k} packet={len(packet)}')
    sampler = bg._resolve_sampler(gen_batch)
    inputs = mx.concatenate([state.next_main, state.drafts])
    if CFG['h1']: FH.set_margin(0.005)
    try:
        vr = bg._call_backbone_captured(gen_batch.model, inputs[None, :], gen_batch.prompt_cache, n_confirmed=1, capture_layer_ids=bg._drafter_capture_ids(gen_batch.model))
    finally:
        FH.set_margin(None)
    rows = vr[0][0]
    combined_lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
    if CFG['noverify']:
        result = rows[:, :4].sum().astype(mx.int32).reshape(1)      # wait for the pass, skip the verify ops
    else:
        result = bg._verify_stochastic(sampler, combined_lp, state.drafts, state.draft_accept_lps)
    mx.async_eval(result); MODE['lazy'].append(result)
    return orig_cyc(gen_batch, state, verify_result=vr, stochastic_result=packet)
bg._run_verify_cycle_chain = cyc
orig_vg = L.MistralLarge5DecoderLayer._verify_gdp
def vg(self, streams, cache, sink):
    y = orig_vg(self, streams, cache, sink)
    if self.layer_idx in CFG['kicks'] and Q._is_armed(): mx.async_eval(y)
    return y
L.MistralLarge5DecoderLayer._verify_gdp = vg

def apply(c):
    overlay.set_enabled(lm, sparse_w2=c.get('w2', False))
    CFG['h1'] = c.get('h1', False); FD.state['enabled'] = c.get('h2', False)
    bg._verify_stochastic = FM_VERIFY if c.get('minp', False) else STOCK_VERIFY
    CFG['kicks'] = set(c.get('kicks', ()))
    FM.state['topk'] = FD.state['topk'] = c.get('topk', False)
    for key in ('nodraft', 'noverify', 'plain'): CFG[key] = c.get(key, False)

ZERO_LP = mx.zeros((262144,), dtype=mx.float32); mx.eval(ZERO_LP)
ALL = {'w2': True, 'h1': True, 'h2': True, 'minp': True}
CONFIGS = [
    ('all four', dict(ALL)),
    ('all four + counting top-64', dict(ALL, topk=True)),
    ('all four, unarmed pass', dict(ALL, plain=True)),
    ('all four, no draft work', dict(ALL, nodraft=True)),
    ('all four, no verify ops', dict(ALL, noverify=True)),
    ('all four, no draft, no verify', dict(ALL, nodraft=True, noverify=True)),
    ('all four + kicks', dict(ALL, kicks=(0, 2, 4, 12, 16, 24, 32))),
]
_OLD = [
    ('stock', {}),
    ('sparse w2', {'w2': True}),
    ('w2 + screened head', {'w2': True, 'h1': True}),
    ('w2 + head + draft head', {'w2': True, 'h1': True, 'h2': True}),
    ('w2 + head + draft + sparse verify', {'w2': True, 'h1': True, 'h2': True, 'minp': True}),
]
sel = os.environ.get('CONFIGS')
if sel: CONFIGS = [CONFIGS[int(i)] for i in sel.split(',')]
warm = LB.encode(proc, 'Say hi.')
N = int(os.environ.get('N', '360')); ROUNDS = int(os.environ.get('ROUNDS', '2'))
for case in (os.environ.get('CASES', 'story code').split()):
    ids = LB.encode(proc, LB.PROMPTS[case])
    apply({}); LB.generate(adapter, warm, 24, 0)
    MODE.update(m='record', rec=[], i=0, lazy=[]); cap.lines.clear()
    toks, ttft, rate = LB.generate(adapter, ids, N, 77)
    rec = MODE['rec']; ncyc = len(rec); MODE['m'] = 'off'
    print(f"{case}: stock loop (waits on GPU) {rate:.1f} tok/s, {ncyc} cycles, {(len(toks)-2)/rate/ncyc*1e3:.2f} ms/cycle, {(len(toks)-2)/ncyc:.2f} tok/cycle", flush=True)
    res = {}
    for rnd in range(ROUNDS):
        for name, c in CONFIGS:
            apply(c); LB.generate(adapter, warm, 24, 0)       # recompile blocks for this configuration
            MODE.update(m='replay', i=0, lazy=[])
            toks2, _, rate2 = LB.generate(adapter, ids, N, 77)
            mx.eval(*MODE['lazy'][-2:]); MODE['m'] = 'off'
            res.setdefault(name, []).append((len(toks2) - 2) / rate2 / max(MODE['i'], 1) * 1e3)
    base = min(res[CONFIGS[0][0]])
    for name, _ in CONFIGS:
        v = res[name]; print(f"   {name:36s} {min(v):6.2f} ms/cycle ({min(v)-base:+.2f})  -> {(len(toks)-2)/ncyc/min(v)*1e3:6.1f} tok/s   rounds {' '.join(f'{x:.2f}' for x in v)}", flush=True)
apply({})
