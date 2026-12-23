#!/usr/bin/env python3
"""In-pass A/B of the sparse down-projection's group size (mask words per simdgroup): ms per armed verify pass, pipelined."""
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
NBS = [int(a) for a in sys.argv[2:]] or [4, 2, 1, 8]
for rows in (2, 3):
    res = {nb: [] for nb in NBS}; last = {}
    for rnd in range(4):
        for nb in NBS:
            overlay.NB_OVERRIDE[0] = nb; overlay.set_enabled(lm); t, o = bench(rows); res[nb].append(t); last[nb] = o
    print(f'rows={rows}: ' + '  '.join(f'nb={nb}: {min(res[nb]):.2f} ms ({" ".join(f"{x:.2f}" for x in res[nb])})' for nb in NBS)
          + '  | same logits as nb=4: ' + ' '.join(f'{nb}:{bool(mx.all(last[nb] == last[NBS[0]]).item())}' for nb in NBS[1:]), flush=True)
