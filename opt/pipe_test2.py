#!/usr/bin/env python3
"""GPU-bound pass time (pipelined greedy chain): server path (armed verify kernels) vs plain call, rows 2-4."""
import sys, time, os, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches import mlx_lm_mtp as M
M.set_mtp_active(True); M.set_mtp_depth(3, fixed=True); M.apply_mlx_lm_mtp_patch()
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
if os.environ.get('OVERLAY', '0') == '1':
    from fastnano import overlay
    overlay.install(lm, verbose=False)
ids = np.load('val/gen_story.npy').tolist(); extra = np.load('val/gen_code.npy').tolist()
def fwd(mode, inp):
    if mode == 'armed':
        r = bg._call_backbone_captured(lm, inp, CACHE[0], n_confirmed=1); return r[0]
    return lm(inp, cache=CACHE[0], return_hidden=True).logits
CACHE = [None]
def run(mode, rows, n=60):
    CACHE[0] = lm.make_cache(); out = lm(mx.array([ids[:256]]), cache=CACHE[0]); tok = mx.argmax(out.logits[:, -1, :], axis=-1).reshape(1, 1); mx.eval(tok)
    for _ in range(4):
        inp = mx.concatenate([tok, mx.array([extra[:rows - 1]])], axis=1)
        tok = mx.argmax(fwd(mode, inp)[:, 0, :], axis=-1).reshape(1, 1); mx.eval(tok)
    toks = []; t0 = time.perf_counter()
    for i in range(n):
        inp = mx.concatenate([tok, mx.array([extra[i * 3: i * 3 + rows - 1]])], axis=1)
        tok = mx.argmax(fwd(mode, inp)[:, 0, :], axis=-1).reshape(1, 1)
        mx.async_eval(tok); toks.append(tok)
    mx.eval(tok)
    return (time.perf_counter() - t0) / n * 1e3, [int(t.item()) for t in toks[:6]]
for rows in (2, 3, 4):
    res = {}
    for rnd in range(3):
        for mode in ('plain', 'armed'):
            dt, tk = run(mode, rows); res.setdefault(mode, []).append(dt); res[mode + '_t'] = tk
    print(f"rows={rows}: plain {min(res['plain']):.2f} ms/pass   armed {min(res['armed']):.2f} ms/pass   ({min(res['armed'])-min(res['plain']):+.2f})  same tokens {res['plain_t'] == res['armed_t']}  rounds {' '.join(f'{x:.2f}' for x in res['plain'])} | {' '.join(f'{x:.2f}' for x in res['armed'])}", flush=True)
