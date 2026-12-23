import sys, numpy as np
d = np.load(sys.argv[1]); C = {1: 15.7, 2: 18.5, 3: 21.2}
def show(name, a):
    m = a[:, 0]; f = np.exp(a[:, 1::2]); g = np.exp(a[:, 2::2])       # f[:, j] = q(d_j), g[:, j] = q max at step j
    n = len(a)
    print(f'== {name}: {n} cycles; P(m>=1)={np.mean(m>=1):.3f} P(m>=2)={np.mean(m>=2):.3f} P(m>=3)={np.mean(m>=3):.3f}')
    print('  acceptance of draft 1 by q(d1) bin:')
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)]:
        s = (f[:, 0] >= lo) & (f[:, 0] < hi)
        if s.sum(): print(f'    q(d1) in [{lo:.2f},{hi:.2f}): {s.mean()*100:5.1f}% of cycles, P(acc1)={np.mean(m[s]>=1):.3f}  P(acc1&2)={np.mean(m[s]>=2):.3f}  P(all3)={np.mean(m[s]>=3):.3f}')
    print('  P(acc1&2) by min(q(d1), q(d2)) bin   [needs the 2nd draft computed]:')
    mn = np.minimum(f[:, 0], f[:, 1])
    for lo, hi in [(0, .3), (.3, .6), (.6, .8), (.8, .95), (.95, 1.01)]:
        s = (mn >= lo) & (mn < hi)
        if s.sum(): print(f'    [{lo:.2f},{hi:.2f}): {s.mean()*100:5.1f}%  P(acc1&2)={np.mean(m[s]>=2):.3f}  P(all3)={np.mean(m[s]>=3):.3f}')
    prev = np.r_[0, m[:-1]]
    print('  by previous cycle outcome: ' + '  '.join(f'prev m={v}: {np.mean(prev==v)*100:.0f}% P(acc1)={np.mean(m[prev==v]>=1):.3f} P(acc1&2)={np.mean(m[prev==v]>=2):.3f}' for v in (0, 1, 2, 3) if (prev == v).sum() > 5))
    # replay value of policies (approximate: outcomes of deeper drafts truncated)
    def value(depth):
        tok = 1 + np.minimum(m, depth); t = np.vectorize(C.get)(depth)
        return tok.sum() / t.sum() * 1000
    base = {k: value(np.full(n, k)) for k in (1, 2, 3)}
    print('  replay tok/s: ' + '  '.join(f'fixed {k}: {v:.1f}' for k, v in base.items()))
    best = (0, None)
    for th in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        dep = np.where(f[:, 0] >= th, 2, 1); v = value(dep)
        best = max(best, (v, f'q(d1)>={th}'))
        for th2 in (0.6, 0.8, 0.9, 0.95):
            dep3 = np.where((f[:, 0] >= th) & (f[:, 1] >= th2), 3, dep); v3 = value(dep3)
            best = max(best, (v3, f'q(d1)>={th} -> 2, & q(d2)>={th2} -> 3'))
    print(f'  best gate on own confidence: {best[0]:.1f} tok/s  ({best[1]})   vs best fixed {max(base.values()):.1f}  (+{(best[0]/max(base.values())-1)*100:.1f}%)')
    bestp = (0, None)
    for rule, dep in (('prev m>=1 -> 2', np.where(prev >= 1, 2, 1)), ('prev m>=2 -> 2', np.where(prev >= 2, 2, 1)),
                      ('prev m>=1 -> 2, prev m>=2 -> 3', np.where(prev >= 2, 3, np.where(prev >= 1, 2, 1)))):
        bestp = max(bestp, (value(dep), rule))
    print(f'  best gate on previous outcome: {bestp[0]:.1f} tok/s ({bestp[1]})')
allc = {}
for k in d.files:
    allc.setdefault(k.split('_')[0], []).append(d[k])
for k, v in allc.items():
    show(k, np.concatenate(v))
