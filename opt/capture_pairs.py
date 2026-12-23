#!/usr/bin/env python3
"""Record, for every depth-1 cycle of real generations: the MTP hidden state a draft was made from, the draft
distribution that was used (ids, logq), and the target's min-p distribution at that position (ids, logp).
usage: capture_pairs.py MODEL -> val/pairs.npz"""
import os, sys, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
RT.opts['spec'] = False                       # one chain per cycle, built after the sync: unambiguous pairing
seq = []; cur = {'case': 0}
orig_proj = type(lm)._project_mtp_draft_logits
def proj(self, h):
    if h.shape[-2] == 1: seq.append(('h', cur['case'], h.reshape(-1).astype(mx.float32)))
    return orig_proj(self, h)
type(lm)._project_mtp_draft_logits = proj
orig_verify = bg._verify_stochastic
def verify(sampler, combined_lp, drafts, acc):
    if int(drafts.shape[0]) == 1 and type(acc) is bg.SparseDraftQ:
        ids, logp, exact = minp.support(combined_lp[:1], sampler)
        seq.append(('v', cur['case'], ids[0], logp[0], acc.ids[0], acc.logq[0], drafts[0], exact))
    return orig_verify(sampler, combined_lp, drafts, acc)
bg._verify_stochastic = verify
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
N = int(os.environ.get('N', 700))
for ci, case in enumerate(('story', 'code', 'explain')):
    cur['case'] = ci
    for seed in (11, 12):
        toks, ttft, rate = LB.generate(adapter, LB.encode(proc, LB.PROMPTS[case]), N, seed + 100 * ci)
        seq.append(('end',))
        print(case, seed, len(toks), 'tokens', f'{rate:.1f} tok/s', flush=True)
out = {k: [] for k in ('h', 'case', 'p_ids', 'p_lp', 'q_ids', 'q_lq', 'draft', 'exact')}
last_h = None
for e in seq:
    if e[0] == 'h': last_h = e
    elif e[0] == 'end': last_h = None
    elif e[0] == 'v' and last_h is not None:
        out['h'].append(last_h[2]); out['case'].append(e[1]); out['p_ids'].append(e[2]); out['p_lp'].append(e[3]); out['q_ids'].append(e[4]); out['q_lq'].append(e[5]); out['draft'].append(e[6]); out['exact'].append(e[7])
        last_h = None
arrs = {}
for k, v in out.items():
    if k == 'case': arrs[k] = np.array(v, dtype=np.int32)
    else:
        a = mx.stack(v); mx.eval(a); arrs[k] = np.array(a)
np.savez(os.path.join(LB.HERE, 'val', 'pairs.npz'), **arrs)
p = np.exp(arrs['p_lp'].astype(np.float64)); q = np.exp(arrs['q_lq'].astype(np.float64))
acc = []
for i in range(len(p)):
    qd = dict(zip(arrs['q_ids'][i].tolist(), q[i].tolist())); acc.append(sum(min(pv, qd.get(t, 0.0)) for t, pv in zip(arrs['p_ids'][i].tolist(), p[i].tolist())))
acc = np.array(acc)
print('pairs', len(acc), 'per case', np.bincount(arrs['case']), '| expected acceptance from the recorded q:', ' '.join(f'{n} {acc[arrs["case"] == c].mean()*100:.2f}%' for c, n in enumerate(('story', 'code', 'explain'))), f'| inexact supports {int((arrs["exact"] == 0).sum())}')
