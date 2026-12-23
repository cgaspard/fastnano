#!/usr/bin/env python3
"""Byte sizes of the MTP block's parameters by module, and stage-by-stage serial time of the fold."""
import os, sys, time, numpy as np, mlx.core as mx
from mlx.utils import tree_flatten
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; mtp = lm.mtp
tot = 0; groups = {}
for name, v in tree_flatten(mtp.parameters()):
    key = '.'.join(name.split('.')[:4]) if name.startswith('layers') else name.split('.')[0]
    groups.setdefault(key, [0, set()]); groups[key][0] += v.nbytes; groups[key][1].add(f'{name.split(".")[-1]}{tuple(v.shape)}:{v.dtype}'.replace('mlx.core.', '')); tot += v.nbytes
for k, (b, shapes) in sorted(groups.items(), key=lambda kv: -kv[1][0]):
    print(f'{b/1e6:9.2f} MB  {k:42s} {sorted(shapes)[:4]}')
print(f'{tot/1e6:9.2f} MB  total')
mlp = mtp.layers[0].mlp; print('mlp attrs:', [k for k in mlp.keys()]); att = mtp.layers[0].self_attn; print('attn attrs:', [k for k in att.keys()])
