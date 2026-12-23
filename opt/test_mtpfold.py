#!/usr/bin/env python3
"""Row-selected MTP fold vs oMLX's forward on real loop states: values and serial GPU time.  usage: test_mtpfold.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT, mtpfold as MF
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
RT.opts['spec'] = False
rec = []; N = {'n': 0}
orig = RT._ORIG['chain']
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    N['n'] += 1
    if N['n'] >= 20 and int(committed.shape[0]) == 2 and len(rec) < 24 and N['n'] % 3 == 0:
        mdl = gen_batch.model; lang = bg._mtp_language_model(mdl)
        bg._mtp_head_trim_to(state.mtp_cache, state.hist_offset)
        hr = bg._head_input(mdl, hidden_rows); emb = lang.model.embed_tokens(committed.reshape(1, 2)); mx.eval(hr, emb)
        clones = [bg._clone_mtp_head_cache(state.mtp_cache) for _ in range(6)]
        for cl in clones: mx.eval([c.keys for c in cl], [c.values for c in cl])
        rec.append((lang, hr, emb, clones, [c.offset for c in clones[0]]))
    return orig(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
RT._ORIG['chain'] = chain
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
for case in ('story', 'code'):
    LB.generate(adapter, LB.encode(proc, LB.PROMPTS[case]), 160, 5)
    N['n'] = 0
print('recorded states:', len(rec), '| eligible:', MF.eligible(rec[0][0].mtp))
def reset(i, k):
    for c, off in zip(rec[i][3][k], rec[i][4]): c.offset = off
# values
worst = 0.0; same = 0; tot = 0; cache_same = True
for i, (lang, hr, emb, clones, offs) in enumerate(rec):
    for row in (0, 1):
        reset(i, 0); reset(i, 1)
        ref = mx.take(lang.mtp(emb, hr, cache=clones[0]), mx.array([row]), axis=1)
        got = MF.fold_select(lang.mtp, emb, hr, clones[1], mx.array([row]))
        mx.eval(ref, got)
        a, b = np.array(ref.astype(mx.float32)), np.array(got.astype(mx.float32)); tot += 1; same += a.tobytes() == b.tobytes(); worst = max(worst, float(np.abs(a - b).max()))
        for c0, c1 in zip(clones[0], clones[1]):
            n0 = c0.offset; cache_same &= c0.offset == c1.offset and np.array_equal(np.array(c0.keys[..., :n0, :].astype(mx.float32)), np.array(c1.keys[..., :n0, :].astype(mx.float32))) and np.array_equal(np.array(c0.values[..., :n0, :].astype(mx.float32)), np.array(c1.values[..., :n0, :].astype(mx.float32)))
print(f'row-selected fold vs vendor forward: bit-identical in {same} of {tot}, max |diff| {worst:.4f}; caches identical afterwards: {cache_same}')
# serial time
def timeit(fn, k, reps=10):
    best = 1e9
    for r in range(reps):
        for i in range(len(rec)): reset(i, k)
        dep = mx.zeros((1,), dtype=rec[0][1].dtype)
        for i in range(len(rec)):
            lang, hr, emb, clones, offs = rec[i]
            dep = fn(lang, emb, hr + 0 * dep.reshape(-1)[:1], clones[k])
        t0 = time.perf_counter(); mx.eval(dep); best = min(best, time.perf_counter() - t0)
    return best / len(rec) * 1e6
one = mx.array([1]); zero = mx.array([0])
for rnd in range(2):
    t_full = timeit(lambda lang, emb, hr, cl: mx.take(lang.mtp(emb, hr, cache=cl), one, axis=1), 2)
    t_sel1 = timeit(lambda lang, emb, hr, cl: MF.fold_select(lang.mtp, emb, hr, cl, one), 3)
    t_sel0 = timeit(lambda lang, emb, hr, cl: MF.fold_select(lang.mtp, emb, hr, cl, zero), 4)
    t_one = timeit(lambda lang, emb, hr, cl: lang.mtp(emb[:, :1], hr[:, :1] if hr.ndim == 3 else hr[:1], cache=cl), 5)
    print(f'serial time per fold: vendor 2 entries {t_full:.0f} us | row-selected (row 1) {t_sel1:.0f} us, (row 0) {t_sel0:.0f} us | vendor 1 entry {t_one:.0f} us')
