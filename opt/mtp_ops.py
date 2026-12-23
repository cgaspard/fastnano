#!/usr/bin/env python3
"""Primitives and serial GPU time of the MTP block fold (2 entries), from real loop states.  usage: mtp_ops.py MODEL"""
import os, sys, re, time, tempfile, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
RT.opts['spec'] = False
VIEW = {'Reshape', 'Slice', 'Squeeze', 'ExpandDims', 'Transpose', 'Flatten', 'Unflatten', 'Split', 'Broadcast', 'StopGradient', 'Depends'}
rec = []; N = {'n': 0}
orig = RT._ORIG['chain']
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    N['n'] += 1
    if 20 <= N['n'] < 60 and int(committed.shape[0]) == 2 and len(rec) < 12:
        mdl = gen_batch.model; lang = bg._mtp_language_model(mdl)
        bg._mtp_head_trim_to(state.mtp_cache, state.hist_offset)
        hr = bg._head_input(mdl, hidden_rows); mx.eval(hr, committed, hidden_rows)
        clones = [bg._clone_mtp_head_cache(state.mtp_cache) for _ in range(3)]
        for cl in clones: mx.eval([c.keys for c in cl], [c.values for c in cl])
        rec.append((lang, hr, committed, clones, hidden_rows, mdl))
    return orig(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
RT._ORIG['chain'] = chain
ids = LB.encode(proc, LB.PROMPTS['story'])
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
LB.generate(adapter, ids, 200, 5)
lang, hr, committed, clones, raw, mdl = rec[0]
out = lang.mtp(lang.model.embed_tokens(committed.reshape(1, 2)), hr, cache=clones[0])
f = tempfile.mktemp(suffix='.dot'); mx.export_to_dot(f, out); txt = open(f).read(); os.remove(f)
labels = re.findall(r'label ="([A-Za-z0-9_ ]+)"', txt); prims = [l for l in labels if not l.isdigit()]; real = [p for p in prims if p not in VIEW]
print(f'MTP block fold of 2 entries: {len(prims)} primitives, {len(real)} that may dispatch'); print('   ' + ' > '.join(real))
hn = bg._head_input(mdl, raw); f = tempfile.mktemp(suffix='.dot'); mx.export_to_dot(f, hn); txt = open(f).read(); os.remove(f)
print('head input (trunk norm):', [l for l in re.findall(r'label ="([A-Za-z0-9_ ]+)"', txt) if not l.isdigit() and l not in VIEW])
print('mtp module:', type(lang.mtp).__name__, '| children:', [k for k in lang.mtp.keys()] if hasattr(lang.mtp, 'keys') else '')
# serial GPU time: chain n folds, each one's hidden input depends on the previous output
def chain_time(n=len(rec), reps=8):
    def build(k):
        dep = mx.zeros((1,), dtype=hr.dtype); outs = None
        for i in range(n):
            lang_i, hr_i, com_i, cl_i, _, _ = rec[i]
            o = lang_i.mtp(lang_i.model.embed_tokens(com_i.reshape(1, 2)), hr_i + 0 * dep.reshape(-1)[:1], cache=cl_i[k])
            dep = o
        return dep
    best = 1e9
    for r in range(reps):
        for i in range(n):                                    # reset the clones' offsets
            for c, c0 in zip(rec[i][3][1], rec[i][3][2]): c.offset = c0.offset
        g = build(1); t0 = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t0)
    return best / n * 1e6
t = chain_time(); print(f'MTP block fold, serial chain over {len(rec)} real states: {t:.0f} us each (includes one tiny add per fold)')
