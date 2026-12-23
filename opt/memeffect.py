#!/usr/bin/env python3
"""Does simply holding extra GPU memory slow the decode pass? (baseline x3, then +24 GB dummy arrays, baseline x3)"""
import sys, time, numpy as np, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load('val/gen_story.npy').tolist() + np.load('val/gen_code.npy').tolist()
def time_rows(rows, n=60):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits); pos = 256; ts = []
    for i in range(n + 6):
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        if pos + rows >= len(ids): pos = 256
        t = time.perf_counter(); out = lm(toks, cache=cache, return_hidden=(rows > 1)); mx.eval(out.logits); dt = time.perf_counter() - t
        if i >= 6: ts.append(dt)
    ts = np.array(ts) * 1e3
    return f'{np.median(ts):.3f} (p10 {np.percentile(ts,10):.3f}, p90 {np.percentile(ts,90):.3f})'
for i in range(3): print(f'baseline run {i}: rows=1 {time_rows(1)}   active {mx.get_active_memory()/1e9:.1f} GB', flush=True)
dummy = [mx.zeros((512, 4096, 96), dtype=mx.uint32) + i for i in range(28)]; mx.eval(dummy)
for i in range(3): print(f'+dummy run {i}:   rows=1 {time_rows(1)}   active {mx.get_active_memory()/1e9:.1f} GB', flush=True)
time.sleep(3)
for i in range(2): print(f'+dummy after 3s {i}: rows=1 {time_rows(1)}', flush=True)
del dummy; mx.clear_cache()
for i in range(2): print(f'dummy freed run {i}: rows=1 {time_rows(1)}   active {mx.get_active_memory()/1e9:.1f} GB', flush=True)
