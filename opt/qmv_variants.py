#!/usr/bin/env python3
"""In-chain timing of custom affine-8 GEMV variants for the GDP wqkv_gate projection (real tokens, 1..R rows)."""
import sys, time, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import gdp as G
from fastnano import kernels as K
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load('val/gen_story.npy').tolist() + np.load('val/gen_code.npy').tolist()
ROWS = [int(r) for r in (sys.argv[2] if len(sys.argv) > 2 else '1,3').split(',')]
attns = [l.self_attn for l in lm.model.layers if isinstance(getattr(l, 'self_attn', None), G.MistralGDPAttention)]
print(len(attns), 'GDP layers;', type(attns[0].wqkv_gate).__name__, attns[0].wqkv_gate.weight.shape, attns[0].wqkv_gate.scales.shape,
      attns[0].wqkv_gate.scales.dtype, 'bias' in attns[0].wqkv_gate, getattr(attns[0].wqkv_gate, 'group_size', None), getattr(attns[0].wqkv_gate, 'bits', None))
class Fast:
    def __init__(self, lin, variant, rps, tg): self.lin, self.variant, self.rps, self.tg = lin, variant, rps, tg
    def __call__(self, x):
        if x.ndim == 3 and x.shape[0] == 1 and x.shape[1] <= 6:
            return K.q8_gemv(x, self.lin.weight, self.lin.scales, self.lin.biases, self.variant, self.rps, self.tg)
        return self.lin(x)
# correctness on random inputs
lin = attns[3]['wqkv_gate']
for r in (1, 3):
    x = (mx.random.normal((1, r, 3072)) * 0.5).astype(mx.bfloat16)
    ref = lin(x).astype(mx.float32)
    for v, rps in (('A', 1), ('A', 4), ('B', 4), ('B', 8)):
        y = K.q8_gemv(x, lin.weight, lin.scales, lin.biases, v, rps).astype(mx.float32)
        d = mx.abs(y - ref); mx.eval(d)
        print(f'check r={r} {v}{rps}: max|d| {d.max().item():.4g}  rel {(d.max() / mx.abs(ref).max()).item():.3g}  identical {(y == ref).mean().item()*100:.2f}%')
def reset():
    for l in lm.model.layers:
        for k in [k for k in l.__dict__ if k.startswith('_gdp_block_')]: object.__delattr__(l, k)
def install(spec):
    for a in attns:
        if 'wqkv_gate' in a.__dict__: object.__delattr__(a, 'wqkv_gate')
        if spec is not None: object.__setattr__(a, 'wqkv_gate', Fast(a['wqkv_gate'], *spec))
    reset()
def time_rows(rows, n=40):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits); pos = 256; ts = []
    for i in range(n + 6):
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        if pos + rows >= len(ids): pos = 256
        t = time.perf_counter(); out = lm(toks, cache=cache, return_hidden=(rows > 1)); mx.eval(out.logits); dt = time.perf_counter() - t
        if i >= 6: ts.append(dt)
    return np.percentile(ts, 25) * 1e3
variants = [('orig', None), ('A rps1', ('A', 1, 32)), ('A rps2', ('A', 2, 32)), ('A rps4', ('A', 4, 32)), ('A rps4 tg256', ('A', 4, 256)),
            ('B rps4', ('B', 4, 32)), ('B rps8', ('B', 8, 32)), ('B rps8 tg256', ('B', 8, 256))]
res = {}
for rnd in range(3):
    for name, spec in variants:
        install(spec)
        for r in ROWS: res.setdefault((name, r), []).append(time_rows(r, n=30))
for r in ROWS:
    b = min(res[('orig', r)])
    for name, _ in variants:
        v = res[(name, r)]
        print(f'rows={r} {name:13s}: best {min(v):.3f} ms  (rounds {" ".join(f"{x:.2f}" for x in v)})  vs orig {min(v)-b:+.3f}')
