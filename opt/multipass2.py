#!/usr/bin/env python3
"""k greedy-chained passes in ONE eval (pass j+1 input = argmax of pass j logits => strictly sequential), vs pipelined async loop."""
import sys, time, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
cache = lm.make_cache(); mx.eval(lm(mx.random.randint(1000, 200000, (1, 64)), cache=cache).logits)
tok = mx.array([[7]])
for _ in range(8): mx.eval(lm(tok, cache=cache).logits)
for k in (1, 2, 4, 8, 16):
    def run(t):
        toks = []
        for _ in range(k):
            out = lm(t, cache=cache); t = mx.argmax(out.logits[:, -1, :], axis=-1, keepdims=True); toks.append(t)
        mx.eval(toks); return t
    t = tok
    for _ in range(3): t = run(t)
    n = max(3, 64 // k); s = time.perf_counter()
    for _ in range(n): t = run(t)
    dt = (time.perf_counter() - s) / n / k * 1e3
    print(f'greedy-chained k={k:2d} passes per eval: {dt:.3f} ms per token  ({1e3/dt:.1f} tok/s)')
# pipelined async with lookahead depth d: keep d passes scheduled ahead
for d in (1, 2, 3):
    t = tok; pend = []
    n = 96; s = None
    for i in range(n + 16):
        if i == 16: s = time.perf_counter()
        out = lm(t, cache=cache); t = mx.argmax(out.logits[:, -1, :], axis=-1, keepdims=True); mx.async_eval(t); pend.append(t)
        if len(pend) > d: pend.pop(0).item()
    for p in pend: p.item()
    dt = (time.perf_counter() - s) / n * 1e3
    print(f'async pipelined, lookahead {d}: {dt:.3f} ms per token  ({1e3/dt:.1f} tok/s)')
