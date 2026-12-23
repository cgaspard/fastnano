#!/usr/bin/env python3
"""Replay recorded runs (copy_rec.py) under different copy-draft policies, without the model.
A copy's accepted count is exact given the recorded tokens. An MTP cycle at a recorded MTP anchor uses what was recorded
there; at other positions the run's average MTP cycle for anchors with/without a match.
usage: copy_sim2.py rec.npz [...]"""
import sys, os, importlib.util, numpy as np
V = os.path.expanduser('~/models/mistral-5-nano/.venv/lib/python3.11/site-packages/omlx/patches/mlx_lm_mtp/context_copy.py')   # oMLX's copy drafter, loaded by path
spec = importlib.util.spec_from_file_location('context_copy', V); CC = importlib.util.module_from_spec(spec); spec.loader.exec_module(CC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec2 = importlib.util.spec_from_file_location('copydraft', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fastnano', 'copydraft.py'))
CD = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(CD)
def copy_cost(k): return 17.06 + 1.177 * k
def replay(prompt, out, cyc, policy):
    P = len(prompt); N = len(out); hist = prompt.tolist() + [int(out[0])]
    rng = np.random.RandomState(0)
    anchors = {}; dm = []; dn = []
    for i in range(len(cyc) - 1):
        base, k, m, copy = int(cyc[i, 0]), int(cyc[i, 1]), int(cyc[i, 2]), int(cyc[i, 3])
        if not copy: anchors[base] = (m + 1, (cyc[i + 1, 4] - cyc[i, 4]) * 1e3); dm.append(anchors[base])
    mean_tok = np.mean([a for a, _ in dm]); mean_ms = np.mean([b for _, b in dm])
    cc = CC.ContextCopy(wide_window=policy != 'narrow')
    if policy in ('wide16', 'e8w16', 'e8'): cc._wide_match = 16
    prop = (lambda lim: CD.propose(cc, lim, None, CC)) if policy == 'adaptive' else (lambda lim: cc.propose(lim))
    CC._ENTER_MATCH = 8 if policy in ('e8w16', 'e8') else 12
    pos = 1; T = 0.0; committed = []; ncopy = ctok = 0; miss = 0
    while pos < N:
        cc.extend(hist, committed); hist += committed
        c = prop(N - pos - 1)
        if c:
            a = 0
            while a < len(c) and pos + a < N and c[a] == int(out[pos + a]): a += 1
            adv = min(a + 1, N - pos); T += copy_cost(len(c)); ncopy += 1; ctok += adv
            if policy != 'adaptive': cc.observe(a, len(c))
        else:
            if pos in anchors: adv, ms = anchors[pos]
            else:
                adv = int(mean_tok) + (rng.rand() < mean_tok - int(mean_tok)); ms = mean_ms; miss += 1
            adv = min(adv, N - pos); T += ms
        committed = [int(t) for t in out[pos:pos + adv]]; pos += adv
    return 1e3 * (N - 1) / T, ncopy, ctok
POL = ('narrow', 'wide', 'wide16', 'e8w16', 'adaptive')
tot = {p: [0.0, 0.0] for p in POL}; per = {}
for f in sys.argv[1:]:
    Z = np.load(f)
    for key in sorted({k.rsplit('_', 1)[0] for k in Z.files}):
        prompt, out, cyc = Z[key + '_prompt'], Z[key + '_out'], Z[key + '_cyc']; line = f'{key:18s} recorded {Z[key + "_rate"][0]:6.1f} |'
        for p in POL:
            r, nc, ct = replay(prompt, out, cyc, p); line += f' {p} {r:6.1f} ({nc} copies, {ct} tok) |'
            tot[p][0] += len(out) - 1; tot[p][1] += (len(out) - 1) / r; per.setdefault((key.split('@')[0], p), []).append(r)
        print(line)
print('\nby prompt (mean tok/s): ' + ' '.join(f'{p:>9s}' for p in POL))
for case in sorted({c for c, _ in per}):
    print(f'{case:14s}          ' + ' '.join(f'{np.mean(per[(case, p)]):9.1f}' for p in POL))
print('TOTAL tok/s             ' + ' '.join(f'{tot[p][0] / tot[p][1]:9.1f}' for p in POL))
