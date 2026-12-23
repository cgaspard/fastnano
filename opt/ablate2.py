#!/usr/bin/env python3
"""Skeleton cost (everything heavy removed) and CPU-side graph build vs eval split."""
import sys, time, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import language as L, moe as M, gdp as G, sparse_mqa as S
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
tok = mx.array([[7]])
def fresh():
    cache = lm.make_cache(); mx.eval(lm(mx.random.randint(1000, 200000, (1, 64)), cache=cache).logits); return cache
def split(cache, n=60, warm=8, skip=True):
    for _ in range(warm): mx.eval(lm(tok, cache=cache, skip_logits=skip).logits)
    tb = te = 0.0
    for _ in range(n):
        t0 = time.perf_counter(); out = lm(tok, cache=cache, skip_logits=skip); t1 = time.perf_counter(); mx.eval(out.logits); t2 = time.perf_counter()
        tb += t1 - t0; te += t2 - t1
    return tb / n * 1e3, te / n * 1e3
c = fresh(); b, e = split(c); print(f'full (no head): graph build {b:.3f} ms + eval {e:.3f} ms = {b+e:.3f}')
b, e = split(c, skip=False); print(f'full (with head): graph build {b:.3f} ms + eval {e:.3f} ms = {b+e:.3f}')
# pipelined like a real decode loop (async eval of token t while building t+1)
def pipelined(cache, n=128):
    t = mx.array([[7]]); prev = None
    for _ in range(8): mx.eval(lm(t, cache=cache).logits)
    t0 = time.perf_counter()
    for _ in range(n):
        out = lm(t, cache=cache); t = mx.argmax(out.logits[:, -1, :], axis=-1, keepdims=True); mx.async_eval(t)
        if prev is not None: prev.item()
        prev = t
    prev.item()
    return (time.perf_counter() - t0) / n * 1e3
print(f'pipelined greedy loop: {pipelined(c):.3f} ms/token')
def read2(streams, rl, w, rl2, w2, eps): x = streams[:, :, 0]; return x, x
def read1(streams, rl, w, eps): return streams[:, :, 0]
def write(streams, update, wl, rl, mf): return streams + update[:, :, None, :]
def gdp_id(self, x, mask=None, cache=None, gdn_sink=None):
    if cache is not None: cache.advance(x.shape[1])
    return x
def att_id(self, x, mask=None, cache=None, shared_topk_idx=None): return x, shared_topk_idx
P = [(L, 'wide_read2_rms_norm', read2), (M, 'wide_read_rms_norm', read1), (M, 'wide_write', write), (G.MistralGDPAttention, '__call__', gdp_id),
     (S.MistralSparseMQAAttention, '__call__', att_id), (M.MistralLatentMoE, '__call__', lambda self, a, b: a + b), (M.ClampedReLU2FeedForward, '__call__', lambda self, x: x)]
for o, a, f in P: setattr(o, a, f)
c = fresh(); b, e = split(c); print(f'skeleton (all heavy parts removed, ~190 trivial ops): graph build {b:.3f} ms + eval {e:.3f} ms = {b+e:.3f}')
