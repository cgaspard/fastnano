#!/usr/bin/env python3
"""Copy-draft policy analysis on recorded runs (copy_rec.py). A copied draft is deterministic, so given the tokens the
model went on to sample, how many of a copy's tokens would have been accepted is known exactly; the MTP cycles' yield at
the same anchors is what was recorded. By match length: tokens per ms of MTP cycles vs copies of several lengths.
usage: copy_policy.py rec.npz [rec2.npz ...]"""
import sys, numpy as np
from collections import defaultdict
LS = (2, 3, 4, 5, 7, 10, 15)
def analyse(prompt, out, cyc):
    h = prompt.tolist() + out.tolist(); P = len(prompt); N = len(out)
    idx = defaultdict(list); built = 2                      # 3-gram ending at e -> ends (ascending); built = next end to index
    rows = []
    for i in range(len(cyc)):
        base, k, m, copy, t = int(cyc[i, 0]), int(cyc[i, 1]), int(cyc[i, 2]), int(cyc[i, 3]), cyc[i, 4]
        dur = (cyc[i + 1, 4] - t) * 1e3 if i + 1 < len(cyc) else np.nan
        tail = P + base - 1
        while built <= tail:
            idx[(h[built - 2], h[built - 1], h[built])].append(built); built += 1
        best_end, best_len = -1, 0
        for end in reversed(idx.get((h[tail - 2], h[tail - 1], h[tail]), ())[-33:]):
            if end >= tail: continue
            n = 3; cap = min(64, end + 1)
            while n < cap and h[end - n] == h[tail - n]: n += 1
            if n > best_len: best_end, best_len = end, n
            if n == 64: break
        acc = {}
        for L in LS:
            c = 0
            if best_end >= 0:
                while c < L and best_end + 1 + c < tail + 1 and P + base + c < P + N and h[best_end + 1 + c] == h[P + base + c]: c += 1
            acc[L] = c
        rows.append((best_len, k, m, copy, dur, acc))
    return rows
rows = []; runs = 0
for f in sys.argv[1:]:
    Z = np.load(f)
    for key in sorted({k.rsplit('_', 1)[0] for k in Z.files}):
        rows += [(key.split('@')[0],) + r for r in analyse(Z[key + '_prompt'], Z[key + '_out'], Z[key + '_cyc'])]; runs += 1
print(f'{runs} runs, {len(rows)} cycles')
# cost of copy cycles by drafts (realized)
by = defaultdict(list)
for case, n, k, m, copy, dur, acc in rows:
    if copy and np.isfinite(dur): by[k].append(dur)
print('copy cycles, ms by drafts: ' + ', '.join(f'k={k}: {np.median(v):.1f} (n={len(v)})' for k, v in sorted(by.items()) if len(v) >= 3))
ks = np.array([k for k, v in by.items() if len(v) >= 5]); ms = np.array([np.median(by[k]) for k in ks]); w = np.array([len(by[k]) for k in ks])
B, A = np.polyfit(ks, ms, 1, w=np.sqrt(w)) if len(ks) >= 2 else (1.2, 15.0)
print(f'copy cycle cost model: {A:.2f} + {B:.3f} ms per draft')
mt = defaultdict(list)
for case, n, k, m, copy, dur, acc in rows:
    if not copy and np.isfinite(dur): mt[k].append(dur)
print('MTP cycles, ms by drafts: ' + ', '.join(f'k={k}: {np.median(v):.1f} (n={len(v)})' for k, v in sorted(mt.items())))
def bucket(n):
    for lo, hi in ((0, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 11), (12, 15), (16, 31), (32, 63), (64, 64)):
        if lo <= n <= hi: return (lo, hi)
def table(sel, title):
    print(f'\n{title}\n  match len |  MTP cycles: n, tok/cycle, ms, tok/s | copy tok/s (accepted of L) for L = ' + ', '.join(map(str, LS)) + ' | anchors where the vendor copied')
    agg = defaultdict(lambda: {'n': 0, 'tok': 0, 'ms': 0.0, 'acc': defaultdict(int), 'all': 0, 'cp': 0})
    for case, n, k, m, copy, dur, acc in rows:
        if not sel(case) or not np.isfinite(dur): continue
        a = agg[bucket(n)]; a['all'] += 1
        for L in LS: a['acc'][L] += acc[L]
        if copy: a['cp'] += 1
        else: a['n'] += 1; a['tok'] += m + 1; a['ms'] += dur
    for b in sorted(agg):
        a = agg[b]
        if b[1] < 3: 
            print(f'  {"none":>9s} | {a["n"]:5d} {a["tok"] / max(a["n"], 1):5.2f} {a["ms"] / max(a["n"], 1):5.1f} {1e3 * a["tok"] / max(a["ms"], 1e-9):6.1f} |'); continue
        mtp = 1e3 * a['tok'] / a['ms'] if a['n'] else float('nan')
        cells = []
        for L in LS:
            r = 1e3 * (a['acc'][L] / a['all'] + 1) / (A + B * L)
            cells.append(f'{r:5.0f}{"*" if a["n"] and r > mtp else " "}({a["acc"][L] / a["all"]:4.1f})')
        print(f'  {b[0]:>4d}-{b[1]:<4d} | {a["n"]:5d} {a["tok"] / max(a["n"], 1):5.2f} {a["ms"] / max(a["n"], 1):5.1f} {mtp:6.1f} | ' + ' '.join(cells) + f' | {a["cp"]} of {a["all"]}')
cases = sorted({r[0] for r in rows})
table(lambda c: True, 'ALL RUNS')
for c in cases: table(lambda x, c=c: x == c, c.upper())
