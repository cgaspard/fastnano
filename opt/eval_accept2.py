#!/usr/bin/env python3
"""Draft-acceptance simulator: expected acceptance sum_x min(p(x), q(x)) of draft-head screening variants on recorded
(MTP hidden state, target min-p distribution) pairs.  usage: eval_accept.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
P = np.load(OPT + '/val/pairs.npz'); Hs = np.load(OPT + '/val/mtp_hidden.npy').astype(np.float64)
sel = np.arange(len(P['h']))[:: int(os.environ.get('STEP', 1))]
X = mx.array(P['h'][sel]); Q = X.shape[0]; V = head.weight.shape[0]; NB = V // 64; case = P['case'][sel]
rms = np.sqrt((Hs ** 2).mean(0))                       # per-dimension scale from an independent sample
Xt = X.T; gsum = X.reshape(Q, 4, 768).sum(-1)
# pass 1: per-column residual scale of the sign approximation (w - (mu_G + alpha_G s))
res2 = mx.zeros((3072,))
for a in range(0, V, 16384):
    w = mx.dequantize(head.weight[a:a + 16384], head.scales[a:a + 16384], head.biases[a:a + 16384], group_size=64, bits=8, mode='affine').astype(mx.float32)
    wg = w.reshape(-1, 4, 768); mu = wg.mean(-1, keepdims=True); d = wg - mu; alpha = mx.abs(d).mean(-1, keepdims=True)
    r = (d - alpha * mx.where(d >= 0, 1.0, -1.0)).reshape(-1, 3072)
    res2 = res2 + (r * r).sum(0); mx.eval(res2)
res_rms = np.sqrt(np.array(res2) / V)
imp = rms * res_rms
order_rms = np.argsort(-rms); order_imp = np.argsort(-imp)
print(f'sign-approximation residual per column: rms max {res_rms.max():.4f} median {np.median(res_rms):.4f}; error energy (x rms * residual rms)^2 in the top-N dims: ' + ', '.join(f'{n}: {((imp[order_imp[:n]]**2).sum()/(imp**2).sum())*100:.1f}%' for n in (16, 32, 64, 128, 256, 512)))
KS = (16, 32, 64, 128, 256)
top = mx.array(order_imp[:max(KS)]); Xtop = Xt[top]                         # [256, Q]
def subset(n):                                                                # n columns per amplitude group, the most important ones
    return np.concatenate([np.sort(np.arange(768 * g, 768 * (g + 1))[np.argsort(-imp[768 * g:768 * (g + 1)])[:n]]) for g in range(4)])
SUB = {n: subset(n) for n in (64,)}
def prefix(n):                                                                # by typical |x| alone
    return np.concatenate([np.sort(np.arange(768 * g, 768 * (g + 1))[np.argsort(-rms[768 * g:768 * (g + 1)])[:n]]) for g in range(4)])
PRE = {n: prefix(n) for n in (64, 128, 256, 384)}
E = []; BM = {}
def push(name, sc):                                                           # sc [rows, Q] -> block maxima [rows/64, Q]
    BM.setdefault(name, []).append(sc.reshape(-1, 64, Q).max(1))
t0 = time.time()
for a in range(0, V, 8192):
    w = mx.dequantize(head.weight[a:a + 8192], head.scales[a:a + 8192], head.biases[a:a + 8192], group_size=64, bits=8, mode='affine').astype(mx.float32)
    e = w @ Xt; E.append(e.astype(mx.float16))
    wg = w.reshape(-1, 4, 768); mu = wg.mean(-1, keepdims=True); d = wg - mu; alpha = mx.abs(d).mean(-1)
    s = mx.where(d >= 0, 1.0, -1.0).reshape(-1, 3072)
    mean_part = mu.squeeze(-1) @ gsum.T
    sign_part = mx.zeros_like(mean_part)
    for g in range(4): sign_part = sign_part + alpha[:, g:g + 1] * (s[:, 768 * g:768 * (g + 1)] @ Xt[768 * g:768 * (g + 1)])
    full = mean_part + sign_part; push('sign', full)
    what = (mu + alpha[:, :, None] * s.reshape(-1, 4, 768)).reshape(-1, 3072)
    rtop = (w - what)[:, top]                                                 # residual on the important dims
    for k in KS: push(f'sign+exact{k}', full + rtop[:, :k] @ Xtop[:k])
    for k in (32, 64, 128, 256):                                              # exact important dims only (+ group means of everything)
        push(f'exact{k}only', mean_part + d.reshape(-1, 3072)[:, top[:k]] @ Xtop[:k])
    for n in (64, 128, 256, 384):                                             # unscaled: only the n dims of each group with the largest typical |x|
        part = mx.zeros_like(mean_part)
        for g in range(4):
            cg = mx.array(PRE[n][n * g:n * (g + 1)]); part = part + alpha[:, g:g + 1] * (s[:, cg] @ Xt[cg])
        push(f'pre{4*n}', mean_part + part)
        push(f'pre{4*n}+exact16', mean_part + part + rtop[:, :16] @ Xtop[:16])
    for n, cols in SUB.items():                                               # subsampled sign plane (+ exact 32/64 important dims)
        part = mx.zeros_like(mean_part)
        for g in range(4):
            cg = mx.array(cols[n * g:n * (g + 1)]); part = part + alpha[:, g:g + 1] * (768.0 / n) * (s[:, cg] @ Xt[cg])
        push(f'sub{4*n}', mean_part + part)
        # exact for the top-64 dims, scaled sign sample for the others
        notin = np.setdiff1d(cols, order_imp[:64]); 
    mx.eval(E[-1], *[v[-1] for v in BM.values()])
E = np.array(mx.concatenate(E, 0).T).astype(np.float32)                       # [Q, V]
BM = {k: np.array(mx.concatenate(v, 0).T) for k, v in BM.items()}             # [Q, NB]
print(f'scores done in {time.time()-t0:.0f}s; variants: {list(BM)}', flush=True)
p_ids = P['p_ids'][sel]; p = np.exp(P['p_lp'][sel].astype(np.float64)); LOGMINP = np.log(0.005)
def accept(q, blocks):
    cand = E[q].reshape(NB, 64)[blocks]                                       # exact logits of the candidate tokens
    m = cand.max(); keep = cand >= m + LOGMINP; z = np.exp(cand[keep].astype(np.float64) - m).sum()
    tot = 0.0; bset = set(blocks.tolist())
    for t, pv in zip(p_ids[q].tolist(), p[q].tolist()):
        if pv > 0 and (t >> 6) in bset:
            l = E[q, t]
            if l >= m + LOGMINP: tot += min(pv, np.exp(float(l) - m) / z)
    return tot
def accept_exact(q):
    m = E[q].max(); keep = E[q] >= m + LOGMINP; z = np.exp(E[q][keep].astype(np.float64) - m).sum(); tot = 0.0
    for t, pv in zip(p_ids[q].tolist(), p[q].tolist()):
        l = E[q, t]
        if pv > 0 and l >= m + LOGMINP: tot += min(pv, np.exp(float(l) - m) / z)
    return tot
names = ('story', 'code', 'explain')
def report(tag, acc):
    acc = np.array(acc); print(f'{tag:46s} ' + '  '.join(f'{n} {acc[case == c].mean()*100:6.2f}%' for c, n in enumerate(names)) + f'   all {acc.mean()*100:6.2f}%', flush=True)
report('exact draft head (whole vocabulary)', [accept_exact(q) for q in range(Q)])
rank = {k: np.argsort(-v, axis=1) for k, v in BM.items()}
report('sign, exact refine of the top 64 blocks (current)', [accept(q, rank['sign'][q, :64]) for q in range(Q)])
# two-stage WITHOUT exact dims: static prefix of the sign plane (dims with the largest typical |x| per group) keeps K1 blocks,
# the full sign score ranks those, the top 64 are refined exactly
for s1 in ('pre256', 'pre512', 'pre1024', 'pre1536'):
    for k1 in (128, 256, 512, 1024):
        acc = []
        for q in range(Q):
            c = rank[s1][q, :k1]; fin = c[np.argsort(-BM['sign'][q, c])[:64]]; acc.append(accept(q, fin))
        report(f'{s1} keeps {k1} -> full sign -> 64', acc)
    srt = np.sort(BM[s1], axis=1)[:, ::-1]; thr64 = srt[:, 63]
    for delta in (1.0, 2.0, 4.0):
        acc = []; cnt = []
        for q in range(Q):
            c = np.nonzero(BM[s1][q] >= thr64[q] - delta)[0]; cnt.append(len(c)); fin = c[np.argsort(-BM['sign'][q, c])[:64]]; acc.append(accept(q, fin))
        cnt = np.array(cnt)
        report(f'{s1} within {delta} of its 64th -> full sign -> 64', acc); print(f'      blocks kept: mean {cnt.mean():.0f}, median {np.median(cnt):.0f}, p90 {np.quantile(cnt, .9):.0f}, p99 {np.quantile(cnt, .99):.0f}, max {cnt.max()}')
