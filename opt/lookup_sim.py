#!/usr/bin/env python3
"""Would drafting from text already in the context (prompt lookup) beat the MTP head on recorded trajectories?
A lookup draft is deterministic (q = 1 on one token), so speculative sampling accepts it with probability p(token);
replaying the tokens the model actually sampled gives an unbiased estimate of the accepted run lengths.
usage: lookup_sim.py traj.npz"""
import sys, numpy as np
Z = np.load(sys.argv[1]); cases = sorted({k.rsplit('_', 1)[0] for k in Z.files})
ROW = 1.7; BASE = 14.3 + 0.5                       # ms: 2-row pass + verify/fold; each further row
def cost(L): return BASE + ROW * (L - 1)
def sim(prompt, out, t, nmin, lmax, grow):
    h = np.concatenate([prompt, out]).tolist(); P = len(prompt); N = len(out)
    # the loop's own cycles from the token arrival times: tokens that arrive together belong to one verify cycle
    gaps = np.diff(t, prepend=t[0]); starts = [0] + [i for i in range(1, N) if gaps[i] > 0.002]
    w = np.zeros(N)                                 # ms per token under the MTP loop
    for a, b in zip(starts, starts[1:] + [N]):
        dur = (t[b] - t[a]) * 1e3 if b < N else np.median(np.diff(t[starts])) * 1e3
        w[a:b] = dur / (b - a)
    index = {}                                       # n-gram (nmin) ending at position e (exclusive) -> list of e
    def add(e):
        if e >= nmin: index.setdefault(tuple(h[e - nmin:e]), []).append(e)
    for e in range(1, P + 1): add(e)
    pos = P; T = 0.0; look_tok = look_cyc = look_full = 0; L = grow[0]; mtp_tok = 0
    cyc_starts = set(P + s for s in starts)
    while pos < P + N:
        best_e, best_n = -1, 0
        for e in reversed(index.get(tuple(h[pos - nmin:pos]), [])[-64:]):
            if e >= pos: continue
            n = nmin
            while n < 48 and e - n - 1 >= 0 and h[e - n - 1] == h[pos - n - 1]: n += 1
            if n > best_n: best_n, best_e = n, e
        if best_e >= 0:
            Le = min(L, pos - best_e, P + N - pos)
            c = h[best_e:best_e + Le]; m = 0
            while m < Le and pos + m < P + N and c[m] == h[pos + m]: m += 1
            adv = min(m + 1, P + N - pos); T += cost(Le); look_tok += adv; look_cyc += 1
            if m == Le: look_full += 1; L = min(lmax, grow[min(len(grow) - 1, grow.index(L) + 1)] if L in grow else lmax)
            else: L = grow[0]
            for e in range(pos + 1, pos + adv + 1): add(e)
            pos += adv
        else:                                        # one MTP cycle: to the end of the recorded cycle this position lies in
            nxt = pos + 1
            while nxt < P + N and nxt not in cyc_starts: nxt += 1
            T += w[pos - P:nxt - P].sum(); mtp_tok += nxt - pos
            for e in range(pos + 1, nxt + 1): add(e)
            pos = nxt; L = grow[0]
    return T, w.sum(), look_tok, look_cyc, look_full
print('case          MTP loop tok/s (recorded) | hybrid tok/s by policy (min match, draft lengths) [share of tokens from lookup cycles, tokens per lookup cycle]')
POL = [(3, (4, 8, 15)), (4, (4, 8, 15)), (6, (4, 8, 15)), (8, (4, 8, 15)), (6, (2, 4, 8, 15)), (8, (8, 15)), (12, (8, 15)), (16, (15,))]
for case in cases:
    prompt, out, t = Z[case + '_prompt'], Z[case + '_out'], Z[case + '_t']; N = len(out); line = ''
    for nmin, grow in POL:
        T, Tm, lt, lc, lf = sim(prompt, out, t, nmin, 15, list(grow))
        line += f' | n>={nmin} {"/".join(map(str, grow))}: {1000 * N / T:6.1f} [{100 * lt / N:3.0f}%, {lt / max(lc, 1):4.1f}]'
    print(f'{case:12s} {1000 * N / Tm:6.1f}{line}')
