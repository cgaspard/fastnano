#!/usr/bin/env python3
"""Is the GPU idle while the host builds the next pass? Greedy decode, sync-per-pass vs pipelined (async_eval, lazy token)."""
import sys, time, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load('val/gen_story.npy').tolist()
extra = np.load('val/gen_code.npy').tolist()
def run(mode, rows, n=60):
    cache = lm.make_cache(); out = lm(mx.array([ids[:256]]), cache=cache); tok = mx.argmax(out.logits[:, -1, :], axis=-1).reshape(1, 1); mx.eval(tok)
    # warm
    for _ in range(4):
        out = lm(tok, cache=cache); tok = mx.argmax(out.logits[:, -1, :], axis=-1).reshape(1, 1); mx.eval(tok)
    build = 0.0; toks = []
    t0 = time.perf_counter()
    for i in range(n):
        tb = time.perf_counter()
        if rows > 1:
            inp = mx.concatenate([tok, mx.array([extra[i * 3: i * 3 + rows - 1]])], axis=1)
        else:
            inp = tok
        out = lm(inp, cache=cache, return_hidden=(rows > 1))
        tok = mx.argmax(out.logits[:, 0, :], axis=-1).reshape(1, 1)
        build += time.perf_counter() - tb
        if mode == 'sync': mx.eval(tok)
        elif mode == 'pipe': mx.async_eval(tok)
        toks.append(tok)
    mx.eval(tok)
    dt = (time.perf_counter() - t0) / n * 1e3
    return dt, build / n * 1e3, [int(t.item()) for t in toks[:8]]
for rows in (1, 2, 3):
    res = {}
    for rnd in range(3):
        for mode in ('sync', 'pipe'):
            dt, b, tk = run(mode, rows); res.setdefault(mode, []).append(dt); res[mode + '_b'] = b; res[mode + '_t'] = tk
    print(f"rows={rows}: sync {min(res['sync']):.2f} ms/pass (build {res['sync_b']:.2f})   pipelined {min(res['pipe']):.2f} ms/pass (build {res['pipe_b']:.2f})   same tokens: {res['sync_t'] == res['pipe_t']}   rounds {' '.join(f'{x:.2f}' for x in res['sync'])} | {' '.join(f'{x:.2f}' for x in res['pipe'])}", flush=True)
