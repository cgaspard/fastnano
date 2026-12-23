import sys, numpy as np
d = np.load(sys.argv[1]); C = {1: 15.7, 2: 18.5, 3: 21.2}
IDLE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
for case in ('story', 'code', 'explain'):
    runs = [d[k] for k in d.files if k.startswith(case)]
    tot = {}
    def add(name, tok, t): 
        a = tot.setdefault(name, [0.0, 0.0]); a[0] += tok; a[1] += t
    hh = []
    for a in runs:
        m = a[:, 0]; f = np.exp(a[:, 1::2]); n = len(a)
        f1 = f[:, 0]; pf1 = np.r_[0.0, f1[:-1]]; pm = np.r_[0, m[:-1]]
        hi, phi = f1 >= 0.9, pf1 >= 0.9
        hh.append((np.mean(hi), np.mean(hi[phi]) if phi.sum() else 0, np.mean(hi[~phi])))
        def val(name, dep, extra=0.0):
            add(name, (1 + np.minimum(m, dep)).sum(), np.vectorize(C.get)(dep).sum() + extra)
        val('fixed1', np.full(n, 1)); val('fixed2', np.full(n, 2)); val('fixed3', np.full(n, 3))
        for th in (0.8, 0.9, 0.95):
            dep = np.where(f1 >= th, 2, 1)
            val(f'own q1>={th} (idle {IDLE} on every cycle)', dep, IDLE * n)
            dep3 = np.where((f1 >= th) & (f[:, 1] >= 0.9), 3, dep)
            val(f'own q1>={th}, q2>=0.9 -> 3 (idle on every cycle)', dep3, IDLE * n)
            # lagged: previous draft's confidence decides (free)
            val(f'lagged prev q1>={th} -> 2 (free)', np.where(pf1 >= th, 2, 1))
            val(f'lagged prev q1>={th} & prev accepted -> 2 (free)', np.where((pf1 >= th) & (pm >= 1), 2, 1))
            # hybrid: wait for own confidence only when the previous one was high
            w = pf1 >= th
            val(f'hybrid: wait iff prev q1>={th}; own q1>={th} -> 2', np.where(w & (f1 >= th), 2, 1), IDLE * w.sum())
    print(f'== {case}: P(q1>=0.9)={np.mean([h[0] for h in hh]):.2f}  P(q1>=0.9 | prev>=0.9)={np.mean([h[1] for h in hh]):.2f}  P(q1>=0.9 | prev<0.9)={np.mean([h[2] for h in hh]):.2f}')
    base = max(tot[k][0] / tot[k][1] for k in ('fixed1', 'fixed2', 'fixed3'))
    for k, (tok, t) in sorted(tot.items(), key=lambda kv: -kv[1][0] / kv[1][1])[:9]:
        print(f'   {tok / t * 1000:6.1f} tok/s ({(tok / t / base - 1) * 100:+.1f}%)  {k}')
