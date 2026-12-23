#!/usr/bin/env python3
"""Record, per verify cycle at a fixed draft depth, everything an acceptance rule needs: the target's min-p support of
every row (ids, log p), the drafts, and the proposal each draft was drawn from (candidate ids, log q).
For comparing token-by-token verification with block verification (Sun et al., ICLR 2025) offline.

  DEPTH=3 N=600 python blockv_collect.py MODEL out.npz case[:seed] ...
"""
import os, sys, numpy as np, mlx.core as mx
os.environ.setdefault('FASTNANO_SPEC', '0'); os.environ.setdefault('FASTNANO_DEPTH', '0')
import loop_bench as LB
from omlx.patches.mlx_lm_mtp import batch_generator as bg

path, out = sys.argv[1], sys.argv[2]; cases = sys.argv[3:]
model, proc, adapter, cap = LB.setup(path); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
D = int(os.environ.get('DEPTH', '3')); lm._omlx_mtp_depth = D; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = D
rec = []
orig_v = bg._verify_stochastic
def vwrap(sampler, combined_lp, drafts, q):
    k = int(drafts.shape[0])
    if k == D and type(q) is bg.SparseDraftQ and combined_lp.ndim == 2 and minp._eligible(sampler):
        ids, logp, exact = minp.support(combined_lp[:k + 1], sampler)          # no random numbers: the trajectory is untouched
        mx.eval(ids, logp, exact, drafts, q.ids, q.logq)
        rec.append((np.array(ids), np.array(logp), np.array(drafts).astype(np.int64), np.array(q.ids).astype(np.int64), np.array(q.logq), bool(exact.item())))
    return orig_v(sampler, combined_lp, drafts, q)
bg._verify_stochastic = vwrap
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0)
N = int(os.environ.get('N', '600')); data = {}
for spec in cases:
    case, _, seed = spec.partition(':'); seed = int(seed or 1234)
    rec.clear()
    toks, ttft, rate = LB.generate(adapter, LB.encode(proc, LB.PROMPTS[case]), N, seed)
    r = [x for x in rec if x[5]]
    key = f'{case}_{seed}'
    data[key + '_ids'] = np.stack([x[0] for x in r]); data[key + '_logp'] = np.stack([x[1] for x in r])
    data[key + '_d'] = np.stack([x[2] for x in r]); data[key + '_qids'] = np.stack([x[3] for x in r]); data[key + '_logq'] = np.stack([x[4] for x in r])
    print(f'{case} seed {seed}: {len(toks)} tokens, {len(rec)} verify cycles at depth {D} ({len(r)} exact)', flush=True)
np.savez_compressed(out, **data)
