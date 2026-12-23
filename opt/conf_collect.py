#!/usr/bin/env python3
"""Record, per verify cycle at a fixed draft depth, each draft's own probability under the proposal (q of the sampled
token), the proposal's top probability, and how many drafts were accepted. For studying confidence-gated depth.

  DEPTH=3 N=1500 python conf_collect.py MODEL out.npz case[:seed] ...
"""
import os, sys, numpy as np, mlx.core as mx
os.environ.setdefault('FASTNANO_SPEC', '0'); os.environ.setdefault('FASTNANO_DEPTH', '0')
sys.argv_saved = sys.argv[:]
import loop_bench as LB
from omlx.patches.mlx_lm_mtp import batch_generator as bg

path, out = sys.argv[1], sys.argv[2]; cases = sys.argv[3:]
model, proc, adapter, cap = LB.setup(path); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
D = int(os.environ.get('DEPTH', '3')); lm._omlx_mtp_depth = D; lm._omlx_mtp_depth_fixed = True
rec = []          # ('d', logq_pick, logq_top) lazies | ('v', k, m)
orig_draft = bg._sample_draft_sparse
def draft(sampler, lp, top_k):
    tok, ids, logq = orig_draft(sampler, lp, top_k)
    pick = mx.argmax((ids.reshape(-1) == tok.reshape(-1)[0].astype(ids.dtype)).astype(mx.int32))
    rec.append(('d', logq.reshape(-1)[pick], logq.reshape(-1)[0]))
    return tok, ids, logq
bg._sample_draft_sparse = draft
orig_settled = bg._settled_verify
def settled(packet, sampler, combined, drafts, accept_lps):
    k = int(drafts.shape[0]); rec.append(('v', k, int(packet[0])))
    return orig_settled(packet, sampler, combined, drafts, accept_lps)
bg._settled_verify = settled
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0)
N = int(os.environ.get('N', '1500')); data = {}
for spec in cases:
    case, _, seed = spec.partition(':'); seed = int(seed or 1234)
    rec.clear()
    toks, ttft, rate = LB.generate(adapter, LB.encode(proc, LB.PROMPTS[case]), N, seed)
    lazies = [x for r in rec if r[0] == 'd' for x in r[1:]]
    mx.eval(*lazies)
    rows, pend = [], []
    for r in rec:                                       # drafts recorded after a verify belong to the NEXT verify
        if r[0] == 'd':
            pend.append((float(r[1].item()), float(r[2].item())))
        else:
            k, m = r[1], r[2]
            dr = pend[:k] if len(pend) >= k else None
            if dr is not None and k == D:
                rows.append([m] + [v for d in dr for v in d])
            pend = pend[k:] if dr is not None else []
    a = np.asarray(rows, dtype=np.float64); data[f'{case}_{seed}'] = a
    acc = [float((a[:, 0] > j).mean()) for j in range(D)]
    print(f'{case} seed {seed}: {len(toks)} tokens, {len(a)} cycles, P(m>j)={["%.3f" % x for x in acc]} rate {rate:.1f}', flush=True)
np.savez(out, **data)
