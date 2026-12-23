#!/usr/bin/env python3
"""Bit-exactness of the fused router kernel against the stock five-op path, on real router logits."""
import os, sys, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as MOE
from fastnano import router as R
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
ids = np.load(HERE + '/val/gen_story.npy').tolist()[:500] + np.load(HERE + '/val/gen_code.npy').tolist()[:500]
cap = []
orig = MOE.MistralLatentMoE._route
def spy(self, x):
    cap.append((self, self.gate(x))); return orig(self, x)
MOE.MistralLatentMoE._route = spy
cache = lm.make_cache(); mx.eval(lm(mx.array([ids]), cache=cache).logits)
MOE.MistralLatentMoE._route = orig
print(f'{len(cap)} router calls captured, logits {cap[0][1].shape} {cap[0][1].dtype}; bias dtype {cap[0][0].router_biases.dtype}, scale {cap[0][0].routed_scaling_factor}')
tot = bad_i = bad_w = bad_set = 0; maxrel = 0.0
for moe, logits in cap:
    T = logits.shape[1]
    for lo in range(0, T, 2):
        lg = logits[:, lo:lo + 2]
        assert R.eligible(moe, lg)
        scores, neg = MOE._route_scores(lg, moe.router_biases, True, False)
        i0 = mx.argpartition(neg, kth=moe.top_k - 1, axis=-1)[..., : moe.top_k]
        w0 = MOE._scale_route_weights(mx.take_along_axis(scores, i0, axis=-1), moe.routed_scaling_factor, moe.norm_topk_prob)
        i1, w1 = R.route(lg, moe.router_biases, moe.routed_scaling_factor, moe.top_k)
        a, b, c, d = (np.asarray(v) for v in (i0, i1, w0, w1))
        n = a.shape[1]
        tot += n
        bad_i += int((a != b).any(axis=-1).sum())
        bad_set += int((np.sort(a, -1) != np.sort(b, -1)).any(axis=-1).sum())
        bad_w += int((c.view(np.uint32) != d.view(np.uint32)).any(axis=-1).sum())
        maxrel = max(maxrel, float(np.abs(c - d).max() / np.abs(c).max()))
print(f'rows compared: {tot}; index rows differing: {bad_i} (as sets: {bad_set}); weight rows not bit-identical: {bad_w}; max relative weight diff {maxrel:.2e}')
print('index dtype stock', i0.dtype, 'mine', i1.dtype, '| weight dtype stock', w0.dtype, 'mine', w1.dtype)
