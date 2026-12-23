#!/usr/bin/env python3
"""Fraction of exactly-zero hidden activations after the clamped squared-ReLU, for routed experts, shared experts and dense FFNs.
(Zero hidden units contribute exactly nothing to the down projection, so their weight columns need not be read.)"""
import sys, json, numpy as np, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as M
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load('val/gen_story.npy').tolist()[:700] + np.load('val/gen_code.npy').tolist()[:700]
rec = {'shared': [], 'ffn': [], 'routed': []}
orig_ff = M.ClampedReLU2FeedForward.__call__
def ff(self, x):
    h = M.clamped_relu2(self.w1(x), self.clamp_scale)
    rec['ffn' if self.w1.weight.shape[0] > 5000 else 'shared'].append((h == 0).astype(mx.float32).mean(axis=(0, 1, 2) if h.ndim == 3 else None))
    return self.w2(h)
M.ClampedReLU2FeedForward.__call__ = ff
orig_sw = M.SwitchClampedReLU2MLP.__call__
def sw(self, x, indices, scores=None, weighted_sum=False):
    xx = mx.expand_dims(x, (-2, -3))
    h = M.clamped_relu2(self.w1(xx, indices), self.clamp_scale)
    rec['routed'].append((h == 0).astype(mx.float32).mean())
    y = self.w2(h, indices).squeeze(-2)
    return M._combine_experts(y, scores) if weighted_sum else y
M.SwitchClampedReLU2MLP.__call__ = sw
T = 256
out = lm(mx.array([ids[:T]]), cache=lm.make_cache(), skip_logits=True); mx.eval(out.logits, rec)
for k, v in rec.items():
    a = np.array([float(x) for x in v]); print(f'{k:7s} layers={len(a):2d} zero fraction mean {a.mean():.3f}  min {a.min():.3f} max {a.max():.3f}   per-layer: {np.round(a, 2).tolist()}')
