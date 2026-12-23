#!/usr/bin/env python3
"""Recall, exactness on candidates and speed of the 1-bit screened draft head (fastnano/draft.py)."""
import sys, time, math, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
from fastnano import draft as FD
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
H = np.load('val/head_hidden.npy'); N = H.shape[0]; M = -math.log(0.005); V = lm.lm_head.weight.shape[0]
t = time.perf_counter(); FD.install(lm); print(f'sign plane built in {time.perf_counter()-t:.1f}s, active {mx.get_active_memory()/1e9:.1f} GB')
def soft(z):
    z = z - z.max(); p = np.exp(z) * (z >= -M); return p / p.sum()
ov, top1, ncand, ident, ov4 = [], 0, [], 0, []
lm._get_mtp_draft_lm_head()
for a in range(N):
    h = mx.array(H[a:a + 1])[None].astype(mx.bfloat16)
    z = np.array(lm._project_logits(h)[0, 0]); s = np.array(lm._project_mtp_draft_logits(h)[0, 0]); z4 = np.array(FD._ORIG['project'](lm, h)[0, 0])
    c = np.isfinite(s); ncand.append(int(c.sum())); ident += int((z[c] == s[c]).all()); top1 += int(c[z.argmax()])
    ov.append(np.minimum(soft(z), soft(np.where(c, s, -np.inf))).sum()); ov4.append(np.minimum(soft(z), soft(z4)).sum())
ov = np.array(ov); ov4 = np.array(ov4)
print(f'positions {N}: candidates {np.mean(ncand):.0f}; candidate logits bit-identical to the exact head in {ident}/{N}; exact top-1 among candidates {top1}/{N}')
print(f'overlap with the exact head min-p distribution: screened mean {ov.mean():.4f} (min {ov.min():.3f});  stock 4-bit draft head mean {ov4.mean():.4f} (min {ov4.min():.3f})')
def bench(fn, n=60):
    ts = []
    for i in range(n + 5):
        h = mx.array(H[(i * 7) % 600:(i * 7) % 600 + 1])[None].astype(mx.bfloat16); mx.eval(h)
        t = time.perf_counter(); out = fn(h); mx.eval(out); dt = time.perf_counter() - t
        if i >= 5: ts.append(dt)
    return np.percentile(ts, 25) * 1e3
base = bench(lambda h: h.astype(mx.float32).sum())
print(f'isolated: stock q4 draft head {bench(lambda h: FD._ORIG["project"](lm, h)) - base:.3f} ms; screened draft head {bench(lambda h: lm._project_mtp_draft_logits(h)) - base:.3f} ms (empty eval {base:.3f})')
x = mx.array(H[5]); bits, params = FD.build_planes(lm.lm_head); k1, k2, k3 = FD._kernels(FD.BLOCK, FD.NSEL)
def stage1(h): return k1(inputs=[h.astype(mx.float32).reshape(3072), bits, params], grid=(32 * 4096, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(4096,)], output_dtypes=[mx.float32])[0]
print(f'  stage 1 (sign plane block maxima) alone: {bench(stage1) - base:.3f} ms')
emb = lm.model.embed_tokens
for n in (1, 2):
    for name, on in (('stock', False), ('screened', True)):
        FD.state['enabled'] = on; cache = lm.make_mtp_cache()
        def g(a, n=n, cache=cache): return lm.mtp_forward(a, mx.array([[1000 + j for j in range(n)]]), cache, return_hidden=True, logits_keep=1)[0]
        ts = []
        for i in range(55):
            h = mx.array(H[(i * 7) % 600:(i * 7) % 600 + n])[None].astype(mx.bfloat16); mx.eval(h)
            t = time.perf_counter(); out = g(h); mx.eval(out); dt = time.perf_counter() - t
            if i >= 5: ts.append(dt)
        print(f'  mtp fold n={n} + draft head ({name}): {np.percentile(ts, 25) * 1e3 - base:.3f} ms')
