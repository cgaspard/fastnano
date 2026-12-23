#!/usr/bin/env python3
"""Is row 0 of a 2-entry MTP fold the same as a 1-entry fold? (Needed to chain the next draft on the GPU for either
outcome of a depth-1 cycle.) Real states from the loop; the second entry is junk.  usage: test_unified_rows.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
RT.opts['spec'] = False
res = []; N = {'n': 0}
orig = RT._ORIG['chain']
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    N['n'] += 1
    if 15 <= N['n'] < 75 and int(committed.shape[0]) == 2:
        mdl = gen_batch.model; lang = bg._mtp_language_model(mdl)
        bg._mtp_head_trim_to(state.mtp_cache, state.hist_offset)
        hr = bg._head_input(mdl, hidden_rows); mx.eval(hr, committed)
        c1 = bg._clone_mtp_head_cache(state.mtp_cache); c2 = bg._clone_mtp_head_cache(state.mtp_cache); c3 = bg._clone_mtp_head_cache(state.mtp_cache)
        emb = lang.model.embed_tokens
        t0 = committed[:1]
        junk_tok = mx.array([(int(committed[1].item()) * 7919 + 13) % 200000], dtype=committed.dtype)
        junk_h = hr[:, 1:2] * -0.7 + 0.3
        o1 = lang.mtp(emb(t0.reshape(1, 1)), hr[:, :1], cache=c1)                                   # what the loop does after a rejection
        o2 = lang.mtp(emb(mx.concatenate([t0, committed[1:2]]).reshape(1, 2)), hr[:, :2], cache=c2)   # two real entries
        o3 = lang.mtp(emb(mx.concatenate([t0, junk_tok]).reshape(1, 2)), mx.concatenate([hr[:, :1], junk_h], axis=1), cache=c3)   # junk second entry
        mx.eval(o1, o2, o3)
        a, b, c = [np.array(o.astype(mx.float32))[0, 0] for o in (o1, o2, o3)]
        res.append((float(np.abs(a - b).max()), float(np.abs(a - c).max()), float(np.abs(b - c).max()), float(np.abs(a).max()), a.tobytes() == b.tobytes(), b.tobytes() == c.tobytes()))
        if len(res) == 1: print('mtp cache types:', [type(c).__name__ for c in state.mtp_cache], 'offsets', [getattr(c, 'offset', None) for c in state.mtp_cache], 'out', o1.shape, o1.dtype, flush=True)
    return orig(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
RT._ORIG['chain'] = chain
ids = LB.encode(proc, LB.PROMPTS['story'])
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
LB.generate(adapter, ids, 260, 5)
r = np.array([x[:4] for x in res])
print(f'{len(res)} states: row 0 of [1 entry] vs [2 real entries]: max |diff| {r[:,0].max():.3e} (bit-identical in {sum(x[4] for x in res)}); [2 real] vs [real + junk]: max |diff| {r[:,2].max():.3e} (bit-identical in {sum(x[5] for x in res)}); scale max|h| {r[:,3].max():.2f}')
