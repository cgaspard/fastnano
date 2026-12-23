#!/usr/bin/env python3
"""Find a kernel formulation that reproduces stock routing weights bit for bit (no model needed)."""
import os, sys, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5 import moe as MOE
from fastnano import router as R
rng = np.random.default_rng(0)
lg = mx.array(rng.normal(0, 2.0, (1, 4000, 512)).astype(np.float32)).astype(mx.bfloat16)
bias = mx.array(rng.normal(0, 0.05, (512,)).astype(np.float32))
scores, neg = MOE._route_scores(lg, bias, True, False)
i0 = mx.argpartition(neg, kth=9, axis=-1)[..., :10]
g = mx.take_along_axis(scores, i0, axis=-1)
w0 = MOE._scale_route_weights(g, 3.16, True)
I0, G0, W0 = np.asarray(i0)[0], np.asarray(g)[0], np.asarray(w0)[0]
bits = lambda a: a.view(np.uint32)
VARIANTS = {
 'as written': ('', '(sel_sh[t] / metal::max(sum, 1e-20f)) * scale[0]'),
 'pragma reassociate/contract off': ('#pragma clang fp reassociate(off) contract(off)\n', '(sel_sh[t] / metal::max(sum, 1e-20f)) * scale[0]'),
 'pragma + reciprocal off': ('#pragma clang fp reassociate(off) contract(off) reciprocal(off)\n', '(sel_sh[t] / metal::max(sum, 1e-20f)) * scale[0]'),
 'precise::divide': ('', 'metal::precise::divide(sel_sh[t], metal::max(sum, 1e-20f)) * scale[0]'),
 'divide()': ('', 'metal::divide(sel_sh[t], metal::max(sum, 1e-20f)) * scale[0]'),
}
for name, (pre, expr) in VARIANTS.items():
    src = pre + R._SOURCE.replace('(sel_sh[t] / metal::max(sum, 1e-20f)) * scale[0]', expr).replace('TOPK', '10')
    src = src.replace('weights[size_t(row) * 10 + t] =', 'dbg[size_t(row) * 10 + t] = sel_sh[t];\n        weights[size_t(row) * 10 + t] =')
    try:
        k = mx.fast.metal_kernel(name='fn_route_dbg_' + str(abs(hash(name)) % 10**6), input_names=['logits', 'bias', 'scale'], output_names=['inds', 'weights', 'dbg'], source=src)
        i1, w1, d1 = k(inputs=[lg, bias, mx.array([3.16], dtype=mx.float32)], grid=(512, 4000, 1), threadgroup=(512, 1, 1),
                       output_shapes=[(4000, 10)] * 3, output_dtypes=[mx.uint32, mx.float32, mx.float32])
        mx.eval(i1, w1, d1)
        I1, W1, D1 = np.asarray(i1), np.asarray(w1), np.asarray(d1)
        print(f'{name:34s} inds equal {(I0 == I1).all(axis=1).mean():.4f} | selected scores bit-equal {(bits(G0) == bits(D1)).mean():.4f} | weights bit-equal rows {(bits(W0) == bits(W1)).all(axis=1).mean():.4f} elems {(bits(W0) == bits(W1)).mean():.4f}')
    except Exception as e:
        print(f'{name:34s} failed: {str(e)[:300]}')
