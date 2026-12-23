#!/usr/bin/env python3
"""Marginal GPU latency of the verify step and of the draft draw inside a serial stream: real inputs are recorded from
the loop, then N copies are chained (each one's input depends on the previous result) and evaluated once.
usage: verify_lat.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT, draft as FD
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
REC = {'verify': [], 'draft': []}
ov = bg._verify_stochastic
def verify(sampler, combined_lp, drafts, acc):
    if len(REC['verify']) < 48 and type(acc) is bg.SparseDraftQ:
        a = [combined_lp, drafts, acc.ids, acc.logq]; mx.eval(*a); REC['verify'].append((sampler, *a))
    return ov(sampler, combined_lp, drafts, acc)
bg._verify_stochastic = verify
od = bg._sample_draft_sparse
def sds(sampler, lp, top_k):
    if len(REC['draft']) < 48: mx.eval(lp); REC['draft'].append((sampler, lp))
    return od(sampler, lp, top_k)
bg._sample_draft_sparse = sds
ids = LB.encode(proc, LB.PROMPTS['story'])
for depth in (1, 2):
    lm._omlx_mtp_depth = depth; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = depth
    for v in REC.values(): v.clear()
    LB.generate(adapter, ids, 140, 5)
    bg._verify_stochastic, bg._sample_draft_sparse = ov, od
    vrec = [r for r in REC['verify'] if int(r[2].shape[0]) == depth][:32]; drec = REC['draft'][:32]
    def chain_time(step, n, reps=10):
        def chain():
            dep = mx.zeros((1,), dtype=mx.float32)
            for i in range(n): dep = step(i, dep)
            return dep
        mx.eval(chain()); best = 1e9
        for _ in range(reps):
            g = chain(); t0 = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t0)
        return best / n * 1e6
    nv = len(vrec)
    vin = lambda i, dep: vrec[i][1] + 0 * dep.reshape(-1)[:1]
    base_v = chain_time(lambda i, dep: vin(i, dep)[0, :1], nv)
    din = lambda i, dep: drec[i][1] + 0 * dep.reshape(-1)[:1]
    base_d = chain_time(lambda i, dep: din(i, dep)[0, :1], len(drec))
    for topk, comp in ((False, False), (True, False), (True, True)):
        minp.state['topk'] = FD.state['topk'] = topk; minp.state['compile'] = comp
        tv = chain_time(lambda i, dep: ov(vrec[i][0], vin(i, dep), vrec[i][2], bg.SparseDraftQ(vrec[i][3], vrec[i][4], 262144)).astype(mx.float32), nv)
        td = chain_time(lambda i, dep: od(drec[i][0], din(i, dep), 64)[2], len(drec))
        print(f'depth {depth}: top-64 {"on " if topk else "off"} compiled {"on " if comp else "off"}: verify step {tv - base_v:6.1f} us (n={nv}) | draft draw {td - base_d:6.1f} us   (input-build baselines {base_v:.1f} / {base_d:.1f})', flush=True)
    bg._verify_stochastic, bg._sample_draft_sparse = verify, sds
minp.state['topk'] = FD.state['topk'] = True; minp.state['compile'] = True
