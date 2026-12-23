#!/usr/bin/env python3
"""Cache state after a partly accepted verify pass, for 8-row (per-row snapshots) and 9-16-row passes (the GDP
recurrence is replayed for the accepted prefix).

Two checks, at several text positions and accepted counts m:
  leak   two R-row passes that share the m + 1 real tokens and differ in the rejected tail, rolled back to m, then the
         same probe pass: the probe logits must be bit-identical (nothing of a rejected row may survive).
  state  probe logits after [R-row pass + rollback to m] against the same m + 1 tokens fed without any rollback, in
         three ways (one pass / single-row passes / two passes). Different pass shapes round differently and the
         top-10 expert routing amplifies that, so the spread between the three rollback-free ways is the floor the
         rollback result is compared with.
usage: test_wide_rollback.py MODEL
"""
import os, sys, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay, head as FH
overlay.install(lm, verbose=False); FH.install(lm)
if os.environ.get('STOCK') == '1': overlay.set_enabled(lm, sparse_w2=False, router=False, gdpconv=False)
ids = np.load(HERE + '/val/gen_story.npy').tolist()
rng = np.random.RandomState(5)
def prefix(p):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:p]]), cache=cache).logits); return cache
def verify(cache, toks):
    r = bg._call_backbone_captured(lm, mx.array([toks]), cache, n_confirmed=1); mx.eval(r[0], r[1]); return r
def probe(cache, toks):
    r = bg._call_backbone_captured(lm, mx.array([toks]), cache, n_confirmed=1); mx.eval(r[0]); return np.array(r[0][0].astype(mx.float32))
def dist(l):
    l = l.astype(np.float64); p = np.exp(l - l.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    p = np.where(p >= 0.005 * p.max(-1, keepdims=True), p, 0); return p / p.sum(-1, keepdims=True)
def tv(a, b): return float((0.5 * np.abs(dist(a) - dist(b)).sum(-1)).max())
def rolled(p, real, tail, nxt):
    c = prefix(p); r = verify(c, real + tail)
    assert bg._chain_rollback(lm, c, len(real) - 1, len(real) + len(tail) - 1, r[2])
    return probe(c, nxt)
def plain(p, parts, nxt):
    c = prefix(p)
    for part in parts:
        r = verify(c, part)
        if r[2] is not None: assert bg._chain_rollback(lm, c, len(part) - 1, len(part) - 1, r[2])
    return probe(c, nxt)
res = {}; leak = {}
POS = [int(x) for x in os.environ.get('POS', '180 240 300 360 420 480 540 600 660 720 780 840').split()]
for p in POS:
    for R in (8, 16):
        for m in ((0, 2, 5) if R == 8 else (0, 2, 5, 9, 13)):
            real = ids[p:p + m + 1]; nxt = ids[p + m + 1:p + m + 3]
            t1 = rng.randint(1000, 200000, size=R - m - 1).tolist(); t2 = rng.randint(1000, 200000, size=R - m - 1).tolist()
            a1 = rolled(p, real, t1, nxt); a2 = rolled(p, real, t2, nxt)
            leak.setdefault(R, []).append(float(np.abs(a1 - a2).max()))
            b1 = plain(p, [real], nxt)
            b2 = plain(p, [[t] for t in real], nxt)
            h = (m + 1) // 2
            b3 = plain(p, [real[:h], real[h:]] if h else [real], nxt)
            key = (R, m)
            res.setdefault(key, []).append((tv(a1, b1), tv(a1, b2), tv(b1, b2), tv(b1, b3), tv(b2, b3)))
            mx.clear_cache()
    print(f'position {p} done', flush=True)
print('leak check (max |logit difference| between two rejected tails, must be 0): ' + ', '.join(f'{R}-row passes {max(v):.6f} over {len(v)} cases' for R, v in leak.items()))
print(f'{"rows":>5s} {"acc":>4s} {"n":>3s} | TV of the probe distribution, mean (max):  rollback vs one pass | rollback vs single rows | floor: one pass vs single rows | one pass vs two passes')
allr, allf = [], []
for (R, m), v in sorted(res.items()):
    v = np.array(v); allr += v[:, 0].tolist() + v[:, 1].tolist(); allf += v[:, 2].tolist() + v[:, 3].tolist() + v[:, 4].tolist()
    print(f'{R:5d} {m:4d} {len(v):3d} | ' + ' | '.join(f'{v[:, i].mean():.4f} ({v[:, i].max():.4f})' for i in range(4)))
allr, allf = np.array(allr), np.array(allf)
print(f'ALL: after a rollback mean TV {allr.mean():.4f}, p90 {np.quantile(allr, .9):.4f}, max {allr.max():.4f} (n={len(allr)}); between rollback-free feeds mean {allf.mean():.4f}, p90 {np.quantile(allf, .9):.4f}, max {allf.max():.4f} (n={len(allf)})')
