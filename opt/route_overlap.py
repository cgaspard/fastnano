#!/usr/bin/env python3
"""How much do routed-expert sets overlap between adjacent tokens (decides whether de-duplicating expert reads across verify rows pays)."""
import json, sys, numpy as np, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as moe_mod
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = json.load(open('val/ref_llamacpp.json'))['ids'][:2048]
rec = []
orig = moe_mod.MistralLatentMoE._route
def route(self, x):
    inds, w = orig(self, x); rec.append(inds); return inds, w
moe_mod.MistralLatentMoE._route = route
out = lm(mx.array([ids]), cache=lm.make_cache(), skip_logits=True); mx.eval(out.logits, rec)
R = np.stack([np.array(r[0]) for r in rec])     # (layers, T, 10)
L, T, K = R.shape; print('layers', L, 'tokens', T)
def overlap(d):
    a = R[:, :-d]; b = R[:, d:]
    return (a[..., :, None] == b[..., None, :]).any(-1).mean(-1)   # (L, T-d) fraction of a's experts also in b
for d in (1, 2, 3):
    o = overlap(d); print(f'lag {d}: mean overlap {o.mean():.3f}  per-layer min {o.mean(1).min():.3f} max {o.mean(1).max():.3f}')
# union size for windows of n consecutive tokens (bytes actually needed if de-duplicated)
for n in (2, 3, 4, 6):
    u = [np.mean([len(np.unique(R[l, t:t + n])) for t in range(0, T - n, 7)]) for l in range(L)]
    print(f'window {n}: mean unique experts/layer {np.mean(u):.2f} of {10*n} (dedup saves {100*(1-np.mean(u)/(10*n)):.1f}% of expert bytes)')
cnt = np.bincount(R.reshape(L, -1)[L // 2], minlength=512); print('mid-layer usage: top-10 experts take %.1f%% of routes, experts used %d/512' % (100 * np.sort(cnt)[-10:].sum() / cnt.sum(), (cnt > 0).sum()))
