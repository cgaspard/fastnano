#!/usr/bin/env python3
"""Record the hidden states the draft head is applied to (output of the MTP block) during real generations.
usage: capture_mtp_hidden.py MODEL  -> val/mtp_hidden.npy (float32, [n, 3072]) + val/mtp_hidden_case.npy"""
import os, sys, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT, draft as FD
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
rec = []; cur = {'case': 0}
orig = type(lm)._project_mtp_draft_logits
def proj(self, h):
    if h.shape[-2] == 1: rec.append((cur['case'], h.reshape(-1).astype(mx.float32)))
    return orig(self, h)
type(lm)._project_mtp_draft_logits = proj
lm._omlx_mtp_depth = 1; lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = 1
for ci, case in enumerate(('story', 'code', 'explain')):
    cur['case'] = ci
    toks, ttft, rate = LB.generate(adapter, LB.encode(proc, LB.PROMPTS[case]), 520, 4321 + ci)
    print(case, len(toks), 'tokens', f'{rate:.1f} tok/s', 'recorded so far', len(rec), flush=True)
mx.eval([r[1] for r in rec])
H = np.stack([np.array(r[1]) for r in rec]); C = np.array([r[0] for r in rec], dtype=np.int32)
np.save(os.path.join(LB.HERE, 'val', 'mtp_hidden.npy'), H); np.save(os.path.join(LB.HERE, 'val', 'mtp_hidden_case.npy'), C)
print('saved', H.shape, 'per case', np.bincount(C), 'norm mean', float(np.linalg.norm(H, axis=1).mean()))
