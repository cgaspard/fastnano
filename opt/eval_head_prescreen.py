#!/usr/bin/env python3
"""Could a 1-bit sign pre-screen select the blocks the main head's nibble screen has to read, without ever losing a
token of the min-p support? Measures, on real main-head inputs, the sign-score margin needed to keep every support
token and how many blocks pass at a given margin.  usage: eval_head_prescreen.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
Hh = np.load(OPT + '/val/head_hidden.npy'); X = mx.array(Hh); Q = X.shape[0]; V = head.weight.shape[0]; NB = V // 64
rms = np.sqrt((Hh.astype(np.float64) ** 2).mean(0))
Xt = X.T; gsum = X.reshape(Q, 4, 768).sum(-1)
res2 = mx.zeros((3072,))
for a in range(0, V, 16384):
    w = mx.dequantize(head.weight[a:a + 16384], head.scales[a:a + 16384], head.biases[a:a + 16384], group_size=64, bits=8, mode='affine').astype(mx.float32)
    wg = w.reshape(-1, 4, 768); mu = wg.mean(-1, keepdims=True); d = wg - mu; alpha = mx.abs(d).mean(-1, keepdims=True)
    r = (d - alpha * mx.where(d >= 0, 1.0, -1.0)).reshape(-1, 3072); res2 = res2 + (r * r).sum(0); mx.eval(res2)
res_rms = np.sqrt(np.array(res2) / V); imp = rms * res_rms; order = np.argsort(-imp)
KS = (0, 16, 64, 256); top = mx.array(order[:256]); Xtop = Xt[top]
E = []; S = {k: [] for k in KS}
for a in range(0, V, 8192):
    w = mx.dequantize(head.weight[a:a + 8192], head.scales[a:a + 8192], head.biases[a:a + 8192], group_size=64, bits=8, mode='affine').astype(mx.float32)
    E.append((w @ Xt).astype(mx.float32))
    wg = w.reshape(-1, 4, 768); mu = wg.mean(-1, keepdims=True); d = wg - mu; alpha = mx.abs(d).mean(-1)
    s = mx.where(d >= 0, 1.0, -1.0).reshape(-1, 3072)
    full = mu.squeeze(-1) @ gsum.T
    for g in range(4): full = full + alpha[:, g:g + 1] * (s[:, 768 * g:768 * (g + 1)] @ Xt[768 * g:768 * (g + 1)])
    rtop = (w - (mu + alpha[:, :, None] * s.reshape(-1, 4, 768)).reshape(-1, 3072))[:, top]
    for k in KS: S[k].append((full + (rtop[:, :k] @ Xtop[:k] if k else 0)).astype(mx.float32))
    mx.eval(E[-1], *[v[-1] for v in S.values()])
E = np.array(mx.concatenate(E, 0).T)                                            # [Q, V] exact logits
M = -np.log(0.005)
Lmax = E.max(1, keepdims=True); sup = E >= Lmax - M                             # min-p support (temperature 1)
print(f'{Q} main-head inputs; support size mean {sup.sum(1).mean():.1f}, max {sup.sum(1).max()}; exact logit: max mean {Lmax.mean():.1f}, vocabulary mean {E.mean():.2f}, std {E.std():.2f}')
for k in KS:
    Sk = np.array(mx.concatenate(S[k], 0).T); err = Sk - E
    BM = Sk.reshape(Q, NB, 64).max(2); smax = Sk.max(1)
    # margin needed per query so that every support token's block passes: s* - blockmax(block of token)
    need = np.zeros(Q)
    for q in range(Q):
        blocks = np.unique(np.nonzero(sup[q])[0] >> 6); need[q] = (smax[q] - BM[q, blocks]).max()
    line = f'sign+exact{k:<3d}: score error std {err.std():.3f}, max |err| {np.abs(err).max():.2f}, on support tokens std {err[sup].std():.3f} max {np.abs(err[sup]).max():.2f} | needed margin: median {np.median(need):.2f}, p99 {np.quantile(need, .99):.2f}, max {need.max():.2f}'
    print(line)
    for mg in (8, 10, 12, 16, 20, 24):
        cnt = (BM >= (smax[:, None] - mg)).sum(1)
        print(f'      margin {mg:2d}: blocks passing mean {cnt.mean():7.1f}, median {np.median(cnt):6.0f}, p90 {np.quantile(cnt, .9):6.0f}, max {cnt.max():5d}; queries losing a support token: {(need > mg).sum()}')
