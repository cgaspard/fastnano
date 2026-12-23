#!/usr/bin/env python3
"""Can a context-dependent reshaping of the draft distribution raise acceptance? Fit on half of the recorded pairs,
test on the other half.  (no model needed)"""
import os, numpy as np
OPT = os.path.dirname(os.path.abspath(__file__))
P = np.load(OPT + '/val/pairs.npz'); case = P['case']; n = len(case)
p_ids, p = P['p_ids'], np.exp(P['p_lp'].astype(np.float64)); q_ids, lq = P['q_ids'], P['q_lq'].astype(np.float64)
LOGMINP = np.log(0.005)
# align: for each pair, target prob on the draft's 64 candidates, and the target mass outside them
pa = np.zeros((n, 64)); 
for i in range(n):
    d = dict(zip(p_ids[i].tolist(), p[i].tolist())); pa[i] = [d.get(t, 0.0) for t in q_ids[i].tolist()]
fin = np.isfinite(lq)
def acc(a):                                  # a: per-query exponent [n]
    z = np.where(fin, a[:, None] * lq, -np.inf); m = z.max(1, keepdims=True); keep = z >= m + LOGMINP
    q = np.where(keep, np.exp(z - m), 0.0); q /= q.sum(1, keepdims=True)
    return np.minimum(pa, q).sum(1)
q0 = np.where(fin, np.exp(lq), 0.0); top1 = q0.max(1); srt = np.sort(q0, 1)[:, ::-1]; gap = srt[:, 0] - srt[:, 1]
ent = -(np.where(q0 > 0, q0 * np.log(np.maximum(q0, 1e-300)), 0)).sum(1); nsup = (q0 > 0).sum(1)
grid = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0])
A = np.stack([acc(np.full(n, a)) for a in grid], 1)                    # [n, grid]
rng = np.random.default_rng(0); perm = rng.permutation(n); tr, te = perm[: n // 2], perm[n // 2:]
base = A[:, 5]
print(f'pairs {n}; baseline acceptance train {base[tr].mean()*100:.2f}% test {base[te].mean()*100:.2f}%; oracle per query on this grid: {A.max(1).mean()*100:.2f}%')
print('  best single exponent on train:', grid[A[tr].mean(0).argmax()], f'-> test {A[te, A[tr].mean(0).argmax()].mean()*100:.2f}% ({(A[te, A[tr].mean(0).argmax()].mean()-base[te].mean())*100:+.2f})')
for name, feat in (('top-1 prob', top1), ('entropy', ent), ('top1-top2 gap', gap), ('support size', nsup.astype(float))):
    for nb in (4, 8, 16):
        edges = np.quantile(feat[tr], np.linspace(0, 1, nb + 1)[1:-1]); b = np.searchsorted(edges, feat)
        pick = np.array([A[tr][b[tr] == k].mean(0).argmax() if (b[tr] == k).sum() > 10 else 5 for k in range(nb)])
        got = A[te, pick[b[te]]]
        print(f'  exponent by {name:14s} in {nb:2d} bins: test {got.mean()*100:.2f}% ({(got.mean()-base[te].mean())*100:+.2f})   exponents {grid[pick].tolist()}')
# where is the acceptance lost? by draft confidence
print('  acceptance by draft top-1 prob:')
for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)):
    s = (top1 >= lo) & (top1 < hi)
    if s.sum(): print(f'     q_top1 in [{lo:.2f},{hi:.2f}): {s.mean()*100:5.1f}% of cycles, acceptance {base[s].mean()*100:5.1f}%, oracle-exponent {A[s].max(1).mean()*100:5.1f}%, target top-1 prob {p[s].max(1).mean():.3f}, same top token {np.mean([p_ids[i][p[i].argmax()] == q_ids[i][q0[i].argmax()] for i in np.where(s)[0]])*100:5.1f}%, lost share {((1-base[s]).sum()/(1-base).sum())*100:5.1f}%')
