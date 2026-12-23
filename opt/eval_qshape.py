#!/usr/bin/env python3
"""Does reshaping the draft distribution raise acceptance? sum_x min(p, q') for q' = min-p(draft logits * a) on the
recorded pairs, using the logq / ids that were actually used (top-64 support of the screened draft head).
usage: eval_qshape.py  (no model needed)"""
import os, numpy as np
OPT = os.path.dirname(os.path.abspath(__file__))
P = np.load(OPT + '/val/pairs.npz'); case = P['case']
p_ids, p = P['p_ids'], np.exp(P['p_lp'].astype(np.float64)); q_ids, lq = P['q_ids'], P['q_lq'].astype(np.float64)
n = len(case); names = ('story', 'code', 'explain')
def acc_for(a, minp):
    out = np.zeros(n)
    for i in range(n):
        l = lq[i]; fin = np.isfinite(l)
        z = np.where(fin, a * l, -np.inf); m = z.max(); keep = z >= m + np.log(minp)
        q = np.where(keep, np.exp(z - m), 0.0); q /= q.sum()
        qd = dict(zip(q_ids[i].tolist(), q.tolist()))
        out[i] = sum(min(pv, qd.get(t, 0.0)) for t, pv in zip(p_ids[i].tolist(), p[i].tolist()))
    return out
base = acc_for(1.0, 0.005)
print('recorded draft q (a = 1, min-p 0.005):   ' + '  '.join(f'{nm} {base[case == c].mean()*100:.2f}%' for c, nm in enumerate(names)) + f'  all {base.mean()*100:.2f}%')
for a in (0.7, 0.8, 0.9, 1.1, 1.2, 1.35, 1.5):
    r = acc_for(a, 0.005); print(f'  sharpen a = {a:4.2f}:                       ' + '  '.join(f'{nm} {r[case == c].mean()*100:.2f}%' for c, nm in enumerate(names)) + f'  all {r.mean()*100:.2f}% ({(r.mean()-base.mean())*100:+.2f})')
for mp in (0.001, 0.01, 0.02, 0.05, 0.1):
    r = acc_for(1.0, mp); print(f'  draft min-p = {mp:5.3f}:                   ' + '  '.join(f'{nm} {r[case == c].mean()*100:.2f}%' for c, nm in enumerate(names)) + f'  all {r.mean()*100:.2f}% ({(r.mean()-base.mean())*100:+.2f})')
# how good could any proposal built from this q be? per-query best exponent (oracle) as an upper bound of calibration
best = np.max(np.stack([acc_for(a, 0.005) for a in (0.6, 0.8, 1.0, 1.25, 1.6, 2.0)]), 0)
print(f'  oracle exponent per query (upper bound): ' + '  '.join(f'{nm} {best[case == c].mean()*100:.2f}%' for c, nm in enumerate(names)) + f'  all {best.mean()*100:.2f}%')
# entropy / confidence mismatch
Hp = -(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0)).sum(1); q0 = np.where(np.isfinite(lq), np.exp(lq), 0); Hq = -(np.where(q0 > 0, q0 * np.log(np.maximum(q0, 1e-300)), 0)).sum(1)
print(f'  mean entropy: target {Hp.mean():.3f} nats, draft {Hq.mean():.3f} nats; top-1 prob: target {p.max(1).mean():.3f}, draft {q0.max(1).mean():.3f}; same top token {np.mean([p_ids[i][p[i].argmax()] == q_ids[i][q0[i].argmax()] for i in range(n)])*100:.1f}%')
