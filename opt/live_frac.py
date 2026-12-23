#!/usr/bin/env python3
"""How many hidden units of the shared expert / dense FFN are live (non-zero after clamped ReLU^2), per row and for 2-3 rows?"""
import os, sys, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as MOE
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load(HERE + '/val/gen_story.npy').tolist()
cap = {}
orig = MOE.ClampedReLU2FeedForward.__call__
def spy(self, x):
    h = MOE.clamped_relu2(self.w1(x), self.clamp_scale)
    cap.setdefault(id(self), []).append(h)
    return self.w2(h)
MOE.ClampedReLU2FeedForward.__call__ = spy
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:300]]), cache=cache).logits)
names = {}
for i, l in enumerate(lm.model.layers):
    if l.mlp is None: continue
    if isinstance(l.mlp, MOE.MistralLatentMoE): names[id(l.mlp.shared_experts)] = (i, 'shared', l.mlp.shared_experts)
    else: names[id(l.mlp)] = (i, 'dense', l.mlp)
tot = {'shared': [], 'dense': []}
for k, hs in cap.items():
    i, kind, mod = names[k]
    h = np.asarray(hs[0].astype(mx.float32))[0]          # (T, hidden)
    live = h != 0
    f1 = live.mean(); f2 = (live[:-1] | live[1:]).mean(); f3 = (live[:-2] | live[1:-1] | live[2:]).mean()
    tot[kind].append((i, h.shape[1], f1, f2, f3, mod.w2.weight.nbytes / 1e6))
for kind, rows in tot.items():
    print(kind, 'layers:', len(rows), 'hidden', rows[0][1], 'w2 MB', round(rows[0][5], 1))
    print('   live fraction 1 row: mean %.3f (min %.3f max %.3f) | union of 2 rows %.3f | 3 rows %.3f' % (np.mean([r[2] for r in rows]), min(r[2] for r in rows), max(r[2] for r in rows), np.mean([r[3] for r in rows]), np.mean([r[4] for r in rows])))
    print('   per layer 1-row:', ' '.join('%d:%.2f' % (r[0], r[2]) for r in rows))
