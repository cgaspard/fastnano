#!/usr/bin/env python3
"""GPU time of a verify pass without the host's graph-building time: N chained passes are BUILT first (lazily, each on the
previous one's cache state), then evaluated in one go; compared with the loop's way (build one, submit, build the next).
usage: pass_gpu_time.py MODEL [rows...]"""
import os, sys, time, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay, head as FH
overlay.install(lm, verbose=False); FH.install(lm); FH.set_margin(0.005)
ids = np.load(HERE + '/val/gen_story.npy').tolist()
_async = mx.async_eval
NOKICK = os.environ.get('NOKICK', '1') == '1'        # the model code hands layers 0-8 to the GPU while the rest of a pass is built
class quiet:
    def __enter__(self):
        if NOKICK: mx.async_eval = lambda *a, **k: None
    def __exit__(self, *a): mx.async_eval = _async
N = int(os.environ.get('N', 24))
QUIET = [False]
def run(rows, mode):
    QUIET[0] = mode == 'prebuilt'
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits); pos = 256
    def one():
        nonlocal pos
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        with quiet() if QUIET[0] else open(os.devnull) as _:
            return bg._call_backbone_captured(lm, toks, cache, n_confirmed=1)
    for _ in range(4):
        r = one(); mx.eval(r[0], r[1])
    mx.eval([c.state for c in cache if hasattr(c, 'state')])
    if mode == 'loop':                                   # build, submit, build the next while the GPU works
        t0 = time.perf_counter(); outs = []
        for _ in range(N):
            r = one(); _async(r[0], r[1]); outs.append(r[0])
        mx.eval(outs[-1]); return (time.perf_counter() - t0) / N * 1e3, 0.0
    tb = time.perf_counter(); outs = []
    for _ in range(N):
        r = one(); outs.append(r[0]); outs.append(r[1])
    tb = time.perf_counter() - tb
    t0 = time.perf_counter(); mx.eval(outs); return (time.perf_counter() - t0) / N * 1e3, tb / N * 1e3
for rows in [int(r) for r in sys.argv[2:]] or [2, 3, 4, 8, 16]:
    a = min(run(rows, 'loop')[0] for _ in range(3)); b = min(run(rows, 'prebuilt') for _ in range(3))
    print(f'{rows:2d} rows: build-submit-build loop {a:6.2f} ms per pass | all graphs built first: evaluate {b[0]:6.2f} ms per pass (graph building {b[1]:.2f} ms per pass, outside the timing)', flush=True)
