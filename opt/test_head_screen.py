#!/usr/bin/env python3
"""Exactness and speed of the two-stage output head (fastnano/head.py)."""
import sys, time, math, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
from fastnano import head as FH
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
H = np.load('val/head_hidden.npy'); N = H.shape[0]; M = -math.log(0.005)
t = time.perf_counter(); FH.install(lm); print(f'planes built in {time.perf_counter()-t:.1f}s, active {mx.get_active_memory()/1e9:.1f} GB')
stock = FH._ORIG['project']
tot = {'pos': 0, 'cand': [], 'bad_support': 0, 'cand_notident': 0, 'argmax_diff': 0, 'max_cand_diff': 0.0}
for rows in (1, 3):
    for a in range(0, N - rows + 1, rows):
        h = mx.array(H[a:a + rows])[None].astype(mx.bfloat16)
        FH.set_margin(None); z = np.array(stock(lm, h)[0])
        FH.set_margin(0.005); s = np.array(lm._project_logits(h)[0])
        for r in range(rows):
            zr, sr = z[r], s[r]; tot['pos'] += 1
            sup = zr >= zr.max() - M
            ident = (zr == sr); tot['cand'].append(int(ident.sum()))
            if not ident[sup].all(): tot['bad_support'] += 1
            # dense min-p on the screened logits must select the same support with the same values
            sup2 = sr >= sr.max() - M
            if not (sup2 == sup).all(): tot['bad_support'] += 1
            tot['argmax_diff'] += int(zr.argmax() != sr.argmax())
            # tokens that were refined (within margin of proxy max) but are not bit-identical
            diff = np.abs(zr - sr); refined = diff < 1e-3
            tot['max_cand_diff'] = max(tot['max_cand_diff'], float(diff[sup].max()))
c = np.array(tot['cand'])
print(f"positions {tot['pos']}: support mismatches {tot['bad_support']}, argmax diffs {tot['argmax_diff']}, max |diff| on the support {tot['max_cand_diff']:.3g}")
print(f"tokens bit-identical to the stock head per position: median {np.median(c):.0f}, mean {c.mean():.1f}, min {c.min()}, max {c.max()}")
# isolated timing
def bench(fn, rows, n=60):
    ts = []
    for i in range(n + 5):
        h = mx.array(H[(i * 7) % 600:(i * 7) % 600 + rows])[None].astype(mx.bfloat16); mx.eval(h)
        t = time.perf_counter(); out = fn(h); mx.eval(out); dt = time.perf_counter() - t
        if i >= 5: ts.append(dt)
    return np.percentile(ts, 25) * 1e3
for rows in (1, 2, 3, 4):
    FH.set_margin(None); a = bench(lambda h: lm._project_logits(h), rows)
    FH.set_margin(0.005); b = bench(lambda h: lm._project_logits(h), rows)
    print(f'rows={rows}: stock head {a:.3f} ms, screened {b:.3f} ms')
# in-chain: plain decode passes, interleaved
ids = np.load('val/gen_story.npy').tolist() + np.load('val/gen_code.npy').tolist()
def time_rows(rows, n=40):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits); pos = 256; ts = []
    for i in range(n + 6):
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        if pos + rows >= len(ids): pos = 256
        t = time.perf_counter(); out = lm(toks, cache=cache, return_hidden=(rows > 1)); mx.eval(out.logits); dt = time.perf_counter() - t
        if i >= 6: ts.append(dt)
    return np.percentile(ts, 25) * 1e3
res = {}
for rnd in range(3):
    for name, mp in (('stock', None), ('screened', 0.005)):
        FH.set_margin(mp)
        for r in (1, 2, 3): res.setdefault((name, r), []).append(time_rows(r, n=30))
for r in (1, 2, 3):
    a, b = min(res[('stock', r)]), min(res[('screened', r)])
    print(f'in-chain rows={r}: stock {a:.3f} ms  screened {b:.3f} ms  ({b-a:+.3f})   rounds {" ".join(f"{x:.2f}" for x in res[("stock", r)])} | {" ".join(f"{x:.2f}" for x in res[("screened", r)])}')
