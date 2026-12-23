#!/usr/bin/env python3
"""A/B of overlay switches on the real verify pass (pipelined, GPU-bound): ms per pass, interleaved rounds."""
import os, sys, time, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay
overlay.install(lm, verbose=False)
ids = np.load(HERE + '/val/gen_story.npy').tolist()
def bench(rows, n=40):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits)
    pos = 256
    def one():
        nonlocal pos
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        return bg._call_backbone_captured(lm, toks, cache, n_confirmed=1)
    for _ in range(6):
        r = one(); mx.eval(r[0], r[1])
    t0 = time.perf_counter(); outs = []
    for _ in range(n):
        r = one(); mx.async_eval(r[0], r[1]); outs.append(r[0])
    mx.eval(outs[-1])
    return (time.perf_counter() - t0) / n * 1e3, outs[-1]
SW = sys.argv[2] if len(sys.argv) > 2 else 'router'
for rows in (2, 3):
    res = {False: [], True: []}; last = {}
    for rnd in range(4):
        for on in (False, True):
            overlay.set_enabled(lm, **{SW: on}); t, o = bench(rows); res[on].append(t); last[on] = o
    same = bool(mx.all(last[False] == last[True]).item())
    print(f'rows={rows}: {SW} off {min(res[False]):.2f} ms  on {min(res[True]):.2f} ms  delta {min(res[True]) - min(res[False]):+.2f}   ({" ".join(f"{x:.2f}" for x in res[False])} | {" ".join(f"{x:.2f}" for x in res[True])})  final logits identical: {same}', flush=True)
