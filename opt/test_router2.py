#!/usr/bin/env python3
"""Which float32 formula reproduces the stock routing weights bit for bit?"""
import os, sys, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5 import moe as MOE
rng = np.random.default_rng(0)
lg = mx.array(rng.normal(0, 2.0, (1, 4000, 512)).astype(np.float32)).astype(mx.bfloat16)
bias = mx.array(rng.normal(0, 0.05, (512,)).astype(np.float32))
scores, neg = MOE._route_scores(lg, bias, True, False)
i0 = mx.argpartition(neg, kth=9, axis=-1)[..., :10]
g = mx.take_along_axis(scores, i0, axis=-1)
w0 = MOE._scale_route_weights(g, 3.16, True)
ssum = mx.sum(g, axis=-1, keepdims=True)
S = np.asarray(g)[0]; W = np.asarray(w0)[0]; SUM = np.asarray(ssum)[0, :, 0]
f = np.float32
def bits(a): return a.view(np.uint32)
seq = np.zeros(len(S), np.float32)
for j in range(10): seq = (seq + S[:, j]).astype(np.float32)
pair = ((S[:, 0] + S[:, 1]) + (S[:, 2] + S[:, 3])) + ((S[:, 4] + S[:, 5]) + (S[:, 6] + S[:, 7])) + (S[:, 8] + S[:, 9])
four = (S[:, 0] + S[:, 4] + S[:, 8]) + (S[:, 1] + S[:, 5] + S[:, 9]) + (S[:, 2] + S[:, 6]) + (S[:, 3] + S[:, 7])
print('stock sum == sequential:', (bits(seq) == bits(SUM)).mean(), ' pairwise:', (bits(pair.astype(f)) == bits(SUM)).mean(), ' 4-lane:', (bits(four.astype(f)) == bits(SUM)).mean())
den = np.maximum(SUM, f(1e-20))[:, None]
c = {
  '(s/sum)*k': (S / den).astype(f) * f(3.16),
  's*(k/sum)': S * (f(3.16) / den).astype(f),
  '(s*k)/sum': (S * f(3.16)).astype(f) / den,
  's*(1/sum)*k': (S * (f(1) / den).astype(f)).astype(f) * f(3.16),
  '(s/sum)*k via double': ((S.astype(np.float64) / den) * 3.16).astype(f),
  '(s/sum)*float64(3.16)->f32': ((S / den).astype(f).astype(np.float64) * 3.16).astype(f),
}
for k, v in c.items():
    print(f'{k:32s} bit-identical rows: {(bits(v.astype(f)) == bits(W)).all(axis=1).mean():.4f}   elements: {(bits(v.astype(f)) == bits(W)).mean():.4f}')
# sigmoid check
x = np.asarray(lg.astype(mx.float32))[0]
y = (f(1) / (f(1) + np.exp(np.abs(x)).astype(f))).astype(f); s_np = np.where(x < 0, y, (f(1) - y).astype(f))
print('sigmoid numpy == stock:', (bits(s_np) == bits(np.asarray(scores)[0])).mean())
