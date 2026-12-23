#!/usr/bin/env python3
"""A/B: baseline oMLX runtime vs fastnano overlay. Pass time at 1..4 rows (verify-style, with hidden + rollback-free) and logits equality on real text."""
import sys, time, argparse, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--rows', default='1,2,3,4'); ap.add_argument('--n', type=int, default=40)
ap.add_argument('--check', type=int, default=96); ap.add_argument('--feat', default='sparse_w2')
a = ap.parse_args()
from omlx.patches.mistral_large5.loading import load
from fastnano import overlay
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(a.model, load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load('val/gen_story.npy').tolist() + np.load('val/gen_code.npy').tolist()
feats = {f: True for f in a.feat.split(',') if f}
def prefill(n=256):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:n]]), cache=cache).logits); return cache
def time_rows(rows, n):
    cache = prefill(); pos = 256; ts = []
    for i in range(n + 6):
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        if pos + rows >= len(ids): pos = 256
        t = time.perf_counter(); out = lm(toks, cache=cache, return_hidden=(rows > 1)); mx.eval(out.logits); dt = time.perf_counter() - t
        if i >= 6: ts.append(dt)
    return np.median(ts) * 1e3
def logits_seq(rows, count):
    cache = prefill(); pos = 256; outs = []
    while len(outs) * rows < count:
        toks = mx.array([ids[pos:pos + rows]]); pos += rows
        out = lm(toks, cache=cache, return_hidden=(rows > 1)); l = out.logits.astype(mx.float32); mx.eval(l); outs.append(np.array(l[0]))
    return np.concatenate(outs)
rows_list = [int(r) for r in a.rows.split(',')]
base_t = {r: time_rows(r, a.n) for r in rows_list}
base_l = {r: logits_seq(r, a.check) for r in (1, 3)} if a.check else {}
overlay.install(model, **feats)
fast_t = {r: time_rows(r, a.n) for r in rows_list}
for r in rows_list:
    print(f'rows={r}: baseline {base_t[r]:.3f} ms  fastnano {fast_t[r]:.3f} ms  ({base_t[r]/fast_t[r]:.3f}x, -{base_t[r]-fast_t[r]:.3f} ms)')
for r, bl in base_l.items():
    fl = logits_seq(r, a.check)
    lp_b = bl - np.logaddexp.reduce(bl, axis=-1, keepdims=True); lp_f = fl - np.logaddexp.reduce(fl, axis=-1, keepdims=True)
    kl = (np.exp(lp_b) * (lp_b - lp_f)).sum(-1)
    print(f'equality rows={r} over {bl.shape[0]} positions: argmax agree {100*(bl.argmax(-1)==fl.argmax(-1)).mean():.2f}%  max|dlogit| {np.abs(bl-fl).max():.4f}  mean|dlogit| {np.abs(bl-fl).mean():.5f}  KL mean {kl.mean():.2e} max {kl.max():.2e}')
