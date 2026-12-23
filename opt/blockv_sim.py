#!/usr/bin/env python3
"""Expected accepted drafts per cycle under token-by-token verification vs block verification, on recorded cycles
(exact expectation over the acceptance coins, given the drafts that were drawn).  usage: blockv_sim.py traces.npz"""
import sys, numpy as np
Z = np.load(sys.argv[1]); keys = sorted({k.rsplit('_', 1)[0] for k in Z.files})
COST = {1: 15.01, 2: 17.21, 3: 19.57}
def cycle(ids, logp, d, qids, logq, g):
    """ids/logp [K+1, C] target support; d [K]; qids/logq [K, C]. Returns (E_tok, E_blk, P(tau>=j) tok, blk) for depth g."""
    r = []
    for j in range(g):
        hit = ids[j] == d[j]; lp = logp[j][hit][0] if hit.any() else -np.inf
        hq = qids[j] == d[j]; lq = logq[j][hq][0]
        r.append(np.exp(min(lp - lq, 50.0)) if np.isfinite(lp) else 0.0)
    a = np.minimum(1.0, r); tok_ge = np.cumprod(a)                       # P(tau >= j), j = 1..g
    P = [1.0]
    for j in range(g): P.append(min(1.0, P[-1] * r[j]))
    h = np.zeros(g + 1)
    for j in range(1, g):
        p = np.exp(logp[j].astype(np.float64)); p[~np.isfinite(logp[j])] = 0.0
        qmap = dict(zip(qids[j].tolist(), np.exp(logq[j].astype(np.float64)).tolist()))
        q = np.array([qmap.get(t, 0.0) for t in ids[j].tolist()])
        S = np.maximum(P[j] * p - q, 0.0).sum()
        h[j] = S / (S + 1.0 - P[j]) if S > 0 else 0.0
    h[g] = P[g]
    blk_ge = np.array([1.0 - np.prod(1.0 - h[j:g + 1]) for j in range(1, g + 1)])
    return tok_ge.sum(), blk_ge.sum(), tok_ge, blk_ge
tot = {}
for key in keys:
    ids, logp, d, qids, logq = (Z[f'{key}_{n}'] for n in ('ids', 'logp', 'd', 'qids', 'logq'))
    n = len(d); K = d.shape[1]; case = key.rsplit('_', 1)[0]
    for g in range(1, K + 1):
        res = [cycle(ids[i], logp[i], d[i], qids[i], logq[i], g) for i in range(n)]
        et = np.mean([x[0] for x in res]); eb = np.mean([x[1] for x in res])
        tg = np.mean([x[2] for x in res], 0); bgm = np.mean([x[3] for x in res], 0)
        tot.setdefault((case, g), []).append((n, et, eb, tg, bgm))
print('expected accepted drafts per cycle (token rule -> block rule), tokens per cycle and tok/s at the measured cycle costs')
for case in sorted({k[0] for k in tot}):
    for g in sorted({k[1] for k in tot if k[0] == case}):
        rows = tot[(case, g)]; w = np.array([x[0] for x in rows], float); w /= w.sum()
        et = sum(wi * x[1] for wi, x in zip(w, rows)); eb = sum(wi * x[2] for wi, x in zip(w, rows))
        tg = sum(wi * x[3] for wi, x in zip(w, rows)); bg_ = sum(wi * x[4] for wi, x in zip(w, rows))
        c = COST[g]
        print(f'  {case:8s} depth {g}: {et:.4f} -> {eb:.4f}  ({100*((1+eb)/(1+et)-1):+.2f}% tokens/cycle)   tok/s {1000*(1+et)/c:6.1f} -> {1000*(1+eb)/c:6.1f}   P(tau>=j) token {np.round(tg,3).tolist()} block {np.round(bg_,3).tolist()}  [{int(sum(x[0] for x in rows))} cycles]')
