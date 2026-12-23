#!/usr/bin/env python3
"""Per-pass time when k consecutive token passes are evaluated in ONE eval (teacher-forced), to expose per-pass fixed costs."""
import sys, time, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
cache = lm.make_cache(); mx.eval(lm(mx.random.randint(1000, 200000, (1, 64)), cache=cache).logits)
tok = mx.array([[7]])
for _ in range(8): mx.eval(lm(tok, cache=cache).logits)
for skip in (True, False):
    for k in (1, 2, 4, 8):
        def run():
            outs = [lm(tok, cache=cache, skip_logits=skip).logits for _ in range(k)]
            mx.eval(outs)
        for _ in range(4): run()
        n = max(4, 48 // k); t = time.perf_counter()
        for _ in range(n): run()
        dt = (time.perf_counter() - t) / n / k * 1e3
        print(f'head={"no " if skip else "yes"} k={k}: {dt:.3f} ms per pass')
