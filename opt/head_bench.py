#!/usr/bin/env python3
"""Isolated timings (one eval each, minus an empty-eval baseline): main head at 1-4 rows, 4-bit draft head, MTP block forward."""
import sys, time, numpy as np, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
H = np.load('val/head_hidden.npy'); print('hidden', H.shape)
def bench(fn, n=50):
    ts = []
    for i in range(n + 5):
        a = fn(i, None); mx.eval(a)      # inputs ready
        t = time.perf_counter(); out = fn(i, a); mx.eval(out); dt = time.perf_counter() - t
        if i >= 5: ts.append(dt)
    return np.percentile(ts, 25) * 1e3
def mk(rows, f):
    def fn(i, a):
        if a is None: return mx.array(H[(i * 7) % 600:(i * 7) % 600 + rows])[None].astype(mx.bfloat16)
        return f(a)
    return fn
base = bench(mk(1, lambda a: a.astype(mx.float32).sum()))
print(f'empty eval baseline {base:.3f} ms')
for rows in (1, 2, 3, 4):
    print(f'main head rows={rows}: {bench(mk(rows, lm._project_logits)) - base:.3f} ms   max-only {bench(mk(rows, lambda a: lm._project_logits(a).max(axis=-1))) - base:.3f} ms')
lm._get_mtp_draft_lm_head()
for rows in (1, 2):
    print(f'q4 draft head rows={rows}: {bench(mk(rows, lm._project_mtp_draft_logits)) - base:.3f} ms')
# MTP block forward: fold n committed rows
emb = lm.model.embed_tokens
for n in (1, 2, 3):
    cache = lm.make_mtp_cache()
    def f(a, n=n, cache=cache):
        ids = mx.array([[1000 + j for j in range(n)]])
        return lm.mtp(emb(ids), a, cache=cache)
    t = bench(mk(n, f)) - base
    def g(a, n=n, cache=cache):
        ids = mx.array([[1000 + j for j in range(n)]])
        return lm.mtp_forward(a, ids, cache, return_hidden=True, logits_keep=1)[0]
    t2 = bench(mk(n, g)) - base
    print(f'mtp block fold n={n}: {t:.3f} ms; with q4 draft head (logits_keep=1): {t2:.3f} ms')
