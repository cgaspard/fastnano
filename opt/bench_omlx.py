#!/usr/bin/env python3
"""Raw speed probe of the oMLX mistral_large5 runtime on a converted Nano checkpoint (no server, no sampling)."""
import sys, time, argparse, os
import mlx.core as mx
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--pp', type=int, default=4096)
ap.add_argument('--chunk', default='2048'); ap.add_argument('--tg', type=int, default=128); ap.add_argument('--mtp', action='store_true')
ap.add_argument('--reps', type=int, default=2); ap.add_argument('--depth', type=int, default=0)
a = ap.parse_args()
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
t = time.perf_counter()
model, proc = load(a.model, load_mtp=a.mtp, load_vision=False)
lm = model.language_model
print(f'load {time.perf_counter()-t:.1f}s  active {mx.get_active_memory()/1e9:.1f} GB', flush=True)
mx.random.seed(1)
V = lm.config.vocab_size
def state(cache):
    out = []
    for c in cache:
        s = c.state
        out.extend(x for x in (s if isinstance(s, (list, tuple)) else [s]) if x is not None)
    return out
def flat(xs):
    r = []
    for x in xs:
        if isinstance(x, (list, tuple)): r.extend(flat(x))
        elif x is not None: r.append(x)
    return r
for chunk in [int(c) for c in a.chunk.split(',')]:
    for rep in range(a.reps):
        ids = mx.random.randint(1000, V - 1000, (1, a.pp))
        cache = lm.make_cache(); mx.eval(ids)
        t = time.perf_counter()
        for i in range(0, a.pp, chunk):
            out = lm(ids[:, i:i + chunk], cache=cache, skip_logits=True)
            mx.eval(out.logits, flat([c.state for c in cache]))
        dt = time.perf_counter() - t
        print(f'pp{a.pp} chunk {chunk}: {a.pp/dt:8.1f} tok/s  ({dt:.2f}s) peak {mx.get_peak_memory()/1e9:.1f} GB', flush=True)
        del cache; mx.clear_cache()
if a.tg:
    for depth in ([a.depth] if a.depth else [0, 8192]):
        cache = lm.make_cache()
        if depth:
            ids = mx.random.randint(1000, V - 1000, (1, depth))
            for i in range(0, depth, 2048):
                out = lm(ids[:, i:i + 2048], cache=cache, skip_logits=True); mx.eval(out.logits, flat([c.state for c in cache]))
        tok = mx.array([[1]])
        for rep in range(a.reps + 1):
            n = a.tg if rep else 16
            t = time.perf_counter()
            prev = None; toks = []
            for _ in range(n):
                out = lm(tok, cache=cache)
                tok = mx.argmax(out.logits[:, -1, :], axis=-1, keepdims=True)
                mx.async_eval(tok)
                if prev is not None: toks.append(prev.item())
                prev = tok
            toks.append(prev.item())
            dt = time.perf_counter() - t
            if rep: print(f'tg{n} @ d{depth}: {n/dt:6.2f} tok/s', flush=True)
