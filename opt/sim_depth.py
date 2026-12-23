#!/usr/bin/env python3
"""Replay recorded depth-3 acceptance traces (conf_collect.py) under depth controllers: a cycle at depth d costs C[d] and
yields 1 + min(accepted, d) tokens. Compares fixed depths, the per-trace oracle and variants of runtime._Depth."""
import sys, itertools, numpy as np
C = {1: 15.01, 2: 17.21, 3: 19.57}                       # ms per cycle, interleaved in-process measurement (rt_ab.py)
data = np.load(sys.argv[1] if len(sys.argv) > 1 else 'val/conf_d3.npz')
traces = {k: data[k][:, 0].astype(int) for k in data.files}

class Depth:
    def __init__(self, cost=(1.0, 1.0, 1.147, 1.304), rho=0.9, alpha=0.04, fresh=48, deeper=1.03, shallower=1.0, max_depth=3, prior=0.55, probe=0):
        self.COST, self.RHO, self.ALPHA, self.FRESH, self.DEEPER, self.SHALLOWER = cost, rho, alpha, fresh, deeper, shallower
        self.max_depth = max_depth; self.cur = 1; self.p = [prior] + [None] * (max_depth - 1); self.age = [0] * max_depth
        self.probe = probe; self.cycles = 0
    def _p(self, j):
        if j == 0: return self.p[0]
        prev = self._p(j - 1)
        if self.p[j] is None or self.age[j] > self.FRESH: return self.RHO * prev
        return self.p[j]
    def _score(self, d):
        e = run = 1.0
        for j in range(d):
            run *= self._p(j); e += run
        return e / self.COST[d]
    def observe(self, used, accepted):
        self.cycles += 1
        for j in range(self.max_depth): self.age[j] += 1
        for j in range(used):
            hit = 1.0 if j < accepted else 0.0
            self.p[j] = (1 - self.ALPHA) * self._p(j) + self.ALPHA * hit; self.age[j] = 0
            if not hit: break
        best = max(range(1, self.max_depth + 1), key=self._score)
        if best > self.cur:
            if self._score(best) > self.DEEPER * self._score(self.cur): self.cur = best
        elif best < self.cur:
            if self._score(best) > self.SHALLOWER * self._score(self.cur): self.cur = best

def run(make, tr):
    ctl = make() if make else None; tok = cost = 0.0; hist = [0, 0, 0, 0]
    for m in tr:
        d = ctl.cur if ctl else None
        yield_d = d
        tok += 1 + min(m, d); cost += C[d]; hist[d] += 1
        ctl.observe(d, min(m, d))
    return 1000 * tok / cost, hist

class Fixed:
    def __init__(self, d): self.cur = d
    def observe(self, *a): pass

variants = [('fixed 1', lambda: Fixed(1)), ('fixed 2', lambda: Fixed(2)), ('fixed 3', lambda: Fixed(3)),
            ('old   cost 1.17/1.34 deeper 1.03', lambda: Depth(cost=(1, 1, 1.17, 1.34))),
            ('new   cost 1.147/1.304 deeper 1.03', lambda: Depth()),
            ('new   deeper 1.00', lambda: Depth(deeper=1.0)),
            ('new   deeper 1.00 alpha .02', lambda: Depth(deeper=1.0, alpha=0.02)),
            ('new   deeper 1.00 alpha .01', lambda: Depth(deeper=1.0, alpha=0.01)),
            ('new   deeper 1.00 alpha .08', lambda: Depth(deeper=1.0, alpha=0.08)),
            ('new   deeper 1.00 rho 1.0', lambda: Depth(deeper=1.0, rho=1.0)),
            ('new   deeper 1.00 rho 0.8', lambda: Depth(deeper=1.0, rho=0.8)),
            ('new   deeper 1.00 fresh 16', lambda: Depth(deeper=1.0, fresh=16)),
            ('new   deeper 1.00 fresh 200', lambda: Depth(deeper=1.0, fresh=200)),
            ('new   deeper 1.01 shallower 1.01', lambda: Depth(deeper=1.01, shallower=1.01)),
            ('new   deeper 1.00 shallower 1.02', lambda: Depth(deeper=1.0, shallower=1.02)),
            ('new   deeper 1.00 shallower 1.02 alpha .02', lambda: Depth(deeper=1.0, shallower=1.02, alpha=0.02)),
            ('new   max depth 2, deeper 1.00', lambda: Depth(deeper=1.0, max_depth=2)),
            ('new   max depth 2, deeper 1.00 alpha .02', lambda: Depth(deeper=1.0, max_depth=2, alpha=0.02)),
            ('new   max depth 2, deeper 1.00 shallower 1.02', lambda: Depth(deeper=1.0, shallower=1.02, max_depth=2))]
groups = {'story': [k for k in traces if k.startswith('story')], 'code': [k for k in traces if k.startswith('code')], 'explain': [k for k in traces if k.startswith('explain')]}
print(f'{"controller":46s} ' + ' '.join(f'{g:>8s}' for g in groups) + '     mean   time at depth 1/2/3 (%)')
best_fixed = {}
for name, make in variants:
    out = []; H = np.zeros(4)
    for g, keys in groups.items():
        r = [run(make, traces[k]) for k in keys]; out.append(np.mean([x[0] for x in r])); H += np.sum([x[1] for x in r], axis=0)
    if name.startswith('fixed'):
        for g, v in zip(groups, out): best_fixed[g] = max(best_fixed.get(g, 0), v)
    print(f'{name:46s} ' + ' '.join(f'{v:8.1f}' for v in out) + f'  {np.mean(out):7.2f}   {100*H[1]/H.sum():.0f}/{100*H[2]/H.sum():.0f}/{100*H[3]/H.sum():.0f}')
print(f'{"best fixed depth per prompt":46s} ' + ' '.join(f'{best_fixed[g]:8.1f}' for g in groups) + f'  {np.mean(list(best_fixed.values())):7.2f}')
# per-window oracle: best fixed depth for every window of W cycles (what a perfect local controller could get)
for W in (25, 50, 100, 200):
    out = []
    for g, keys in groups.items():
        v = []
        for k in keys:
            tr = traces[k]; tok = cost = 0.0
            for i in range(0, len(tr), W):
                w = tr[i:i + W]; best = max((1, 2, 3), key=lambda d: (len(w) + np.minimum(w, d).sum()) / (len(w) * C[d]))
                tok += len(w) + np.minimum(w, best).sum(); cost += len(w) * C[best]
            v.append(1000 * tok / cost)
        out.append(np.mean(v))
    print(f'{"hindsight best depth per window of %d cycles" % W:46s} ' + ' '.join(f'{v:8.1f}' for v in out) + f'  {np.mean(out):7.2f}')
