#!/usr/bin/env python3
"""Offline: can a subsampled sign plane pre-select the blocks for the draft screen? Real MTP hidden states.
For each query: exact draft logits (8-bit head), full sign scores (the current screen) and subsampled sign scores.
usage: eval_two_stage.py MODEL"""
import os, sys, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
H = np.load(OPT + '/val/mtp_hidden.npy'); C = np.load(OPT + '/val/mtp_hidden_case.npy')
rng = np.random.default_rng(0); pick = np.sort(rng.choice(len(H), size=min(len(H), int(os.environ.get('Q', 480))), replace=False))
X = mx.array(H[pick]); Q = X.shape[0]; V = head.weight.shape[0]; NB = V // 64
rms = np.sqrt((H ** 2).mean(0)); tot = (rms ** 2).sum()
order = np.argsort(-rms)
print(f'{len(H)} hidden states; per-dimension RMS: max {rms.max():.2f}, median {np.median(rms):.2f}; energy in the top 512 dims {((rms[order[:512]]**2).sum()/tot)*100:.1f}%, top 1024 {((rms[order[:1024]]**2).sum()/tot)*100:.1f}%')
# column subsets: n per amplitude group (4 groups of 768)
def subset(n, how):
    cols = []
    for g in range(4):
        base = np.arange(768 * g, 768 * (g + 1))
        if how == 'stride': cols.append(base[:: 768 // n][:n])
        else: cols.append(np.sort(base[np.argsort(-rms[base])[:n]]))       # largest typical |x| in the group
    return np.concatenate(cols)
SUBS = {('stride', 128): subset(128, 'stride'), ('stride', 256): subset(256, 'stride'), ('rms', 128): subset(128, 'rms'), ('rms', 256): subset(256, 'rms'), ('rms', 64): subset(64, 'rms')}
exact = []; full = []; sub = {k: [] for k in SUBS}
Xt = X.T                                                    # [3072, Q]
gsum = X.reshape(Q, 4, 768).sum(-1)                         # [Q, 4]
for a in range(0, V, 8192):
    w = mx.dequantize(head.weight[a:a + 8192], head.scales[a:a + 8192], head.biases[a:a + 8192], group_size=64, bits=8, mode='affine').astype(mx.float32)
    exact.append(w @ Xt)
    wg = w.reshape(-1, 4, 768); mu = wg.mean(-1, keepdims=True); d = wg - mu; alpha = mx.abs(d).mean(-1)      # [n, 4]
    s = mx.where(d >= 0, 1.0, -1.0).reshape(-1, 3072)
    mean_part = mu.squeeze(-1) @ gsum.T                    # [n, Q]
    sx = s[:, :, None] * 1.0
    full_part = mx.zeros_like(mean_part)
    for g in range(4):
        full_part = full_part + alpha[:, g:g + 1] * (s[:, 768 * g:768 * (g + 1)] @ Xt[768 * g:768 * (g + 1)])
    full.append(mean_part + full_part)
    for key, cols in SUBS.items():
        n = key[1]; part = mx.zeros_like(mean_part)
        for g in range(4):
            cg = mx.array(cols[n * g:n * (g + 1)])
            part = part + alpha[:, g:g + 1] * (768.0 / n) * (s[:, cg] @ Xt[cg])
        sub[key].append(mean_part + part)
    mx.eval(exact[-1], full[-1], *[v[-1] for v in sub.values()])
exact = mx.concatenate(exact, 0).T; full = mx.concatenate(full, 0).T          # [Q, V]
mx.eval(exact, full)
def blockmax(sc): return sc.reshape(Q, NB, 64).max(-1)
bm_full = np.array(blockmax(full)); E = np.array(exact)
top64 = np.argsort(-bm_full, axis=1)[:, :64]
# exact draft min-p support and its blocks
lp = E - (np.log(np.exp(E - E.max(1, keepdims=True)).sum(1, keepdims=True)) + E.max(1, keepdims=True))
def minp_dist(lpq, mask=None):
    z = np.where(mask, lpq, -np.inf) if mask is not None else lpq
    keep = z >= z.max() + np.log(0.005)
    p = np.where(keep, np.exp(z - z.max()), 0.0); return p / p.sum()
def dist_for(blocks, q):
    m = np.zeros(V, bool); m.reshape(NB, 64)[blocks] = True; return minp_dist(lp[q], m)
q_exact = [minp_dist(lp[q]) for q in range(Q)]
q_cur = [dist_for(top64[q], q) for q in range(Q)]
ov_cur = np.array([np.minimum(q_exact[q], q_cur[q]).sum() for q in range(Q)])
print(f'current screen (full sign plane, 64 blocks): overlap with the exact draft distribution mean {ov_cur.mean()*100:.3f}%, min {ov_cur.min()*100:.2f}%, <99%: {int((ov_cur < 0.99).sum())}/{Q}')
for key, lst in sub.items():
    sc = mx.concatenate(lst, 0).T; mx.eval(sc); bm1 = np.array(blockmax(sc)); del sc
    r1 = np.argsort(-bm1, axis=1)
    line = f'{key[0]:6s} {key[1]*4:5d} of 3072 columns:'
    for n1 in (128, 256, 512):
        ov2 = []; rec = []
        for q in range(Q):
            cand = r1[q, :n1]
            fin = cand[np.argsort(-bm_full[q, cand])[:64]]              # stage 2: full sign score on the candidates
            rec.append(len(set(fin.tolist()) & set(top64[q].tolist())) / 64)
            ov2.append((np.minimum(q_exact[q], dist_for(fin, q)).sum(), np.minimum(q_cur[q], dist_for(fin, q)).sum()))
        ov2 = np.array(ov2)
        line += f'  | keep {n1}: same 64 blocks {np.mean(rec)*100:5.1f}%, overlap vs exact {ov2[:,0].mean()*100:.3f}% (min {ov2[:,0].min()*100:.1f}), vs current {ov2[:,1].mean()*100:.3f}%'
    print(line, flush=True)
