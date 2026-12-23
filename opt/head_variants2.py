#!/usr/bin/env python3
"""In-chain timing of the two-stage head with different screening-kernel shapes."""
import sys, time, math, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
from fastnano import head as FH
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
FH.install(lm); stock = FH._ORIG['project']
H = np.load('val/head_hidden.npy'); M = -math.log(0.005)
bad = 0
for rows in (1, 2, 3):
    for a in range(0, 120, rows):
        h = mx.array(H[a:a + rows])[None].astype(mx.bfloat16)
        FH.set_margin(None); z = np.array(stock(lm, h)[0]); FH.set_margin(0.005); s = np.array(lm._project_logits(h)[0])
        for r in range(rows):
            sup = z[r] >= z[r].max() - M
            bad += int(not (z[r] == s[r])[sup].all()) + int(((s[r] >= s[r].max() - M) != sup).any())
print('support mismatches with the new screening kernel:', bad)
ids = np.load('val/gen_story.npy').tolist() + np.load('val/gen_code.npy').tolist()
def time_rows(rows, n=30):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits); pos = 256; ts = []
    for i in range(n + 6):
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        if pos + rows >= len(ids): pos = 256
        t = time.perf_counter(); out = lm(toks, cache=cache, return_hidden=(rows > 1)); mx.eval(out.logits); dt = time.perf_counter() - t
        if i >= 6: ts.append(dt)
    return np.percentile(ts, 25) * 1e3
variants = [('stock', None, None), ('R2 tg64', 2, 64), ('R2 tg128', 2, 128), ('R4 tg128', 4, 128), ('R4 tg256', 4, 256), ('R8 tg256', 8, 256)]
res = {}
for rnd in range(3):
    for name, r, tg in variants:
        if r is None: FH.set_margin(None)
        else:
            FH.set_margin(0.005); FH.SCREEN_R = {1: r, 2: r, 3: r, 4: r}; FH.SCREEN_TG = tg
        for rows in (1, 2, 3): res.setdefault((name, rows), []).append(time_rows(rows))
for rows in (1, 2, 3):
    b = min(res[('stock', rows)])
    for name, _, _ in variants:
        v = res[(name, rows)]; print(f'rows={rows} {name:9s}: best {min(v):.3f} ms ({min(v)-b:+.3f})  rounds {" ".join(f"{x:.2f}" for x in v)}')
