#!/usr/bin/env python3
"""Cost of one verify pass by number of rows (the call the loop makes, pipelined chain), with the overlay / screened head
on or off.  usage: rows_cost.py MODEL [rows...]"""
import os, sys, time, math, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay, head as FH
overlay.install(lm, verbose=False); FH.install(lm)
ids = np.load(HERE + '/val/gen_story.npy').tolist()
ROWS = [int(r) for r in sys.argv[2:]] or [2, 3, 4, 6, 8, 12, 16]
def reset():
    for l in lm.model.layers:
        for k in [k for k in l.__dict__ if k.startswith('_gdp_block_')]: object.__delattr__(l, k)
def bench(rows, n=24):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits); pos = 256
    def one():
        nonlocal pos
        if pos + rows > len(ids): pos = 256
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        return bg._call_backbone_captured(lm, toks, cache, n_confirmed=1)
    for _ in range(4):
        r = one(); mx.eval(r[0], r[1])
    t0 = time.perf_counter(); outs = []
    for _ in range(n):
        r = one(); mx.async_eval(r[0], r[1]); outs.append(r[0])
    mx.eval(outs[-1])
    return (time.perf_counter() - t0) / n * 1e3
VAR = [('overlay + screened head', True, 0.005), ('overlay + exact head', True, None), ('stock kernels + exact head', False, None)]
res = {}
for rnd in range(int(os.environ.get('ROUNDS', 2))):
    for name, ov, minp in VAR:
        overlay.set_enabled(lm, sparse_w2=ov, router=ov, gdpconv=ov); FH.set_margin(minp); reset()
        for rows in ROWS:
            res.setdefault((name, rows), []).append(bench(rows))
print(f'{len(ids)} tokens of text; ms per pass (best of rounds)')
print(f'{"rows":>26s} ' + ' '.join(f'{r:7d}' for r in ROWS))
for name, _, _ in VAR:
    print(f'{name:>26s} ' + ' '.join(f'{min(res[(name, r)]):7.2f}' for r in ROWS))
b = [min(res[(VAR[0][0], r)]) for r in ROWS]
print(f'{"per extra row vs 2 rows":>26s} ' + ' '.join(f'{(v - b[0]) / max(r - ROWS[0], 1):7.2f}' for r, v in zip(ROWS, b)))
