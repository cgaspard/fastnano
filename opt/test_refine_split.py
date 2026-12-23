#!/usr/bin/env python3
"""The split refine kernel must give the same draft logits bit for bit as the one-simdgroup-per-block kernel."""
import os, sys, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
from fastnano import draft as FD
H = np.load(OPT + '/val/mtp_hidden.npy'); bad = 0; n = 0
for parts in (1, 8):
    FD.PARTS = parts; FD._kernels.cache_clear() if hasattr(FD._kernels, 'cache_clear') else None
    outs = []
    for i in range(0, 1006, 4):
        x = mx.array(H[i]); outs.append(np.array(FD.draft_logits(head, x)).tobytes())
    if parts == 1: ref = outs
    else: bad = sum(a != b for a, b in zip(ref, outs)); n = len(outs)
print(f'split refine vs single: {bad} of {n} draft logit vectors differ')
