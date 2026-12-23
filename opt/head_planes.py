#!/usr/bin/env python3
"""Offline statistics for two-stage output heads: proxy error of truncated bit planes (4/2/1-bit) vs the exact 8-bit head,
candidate counts for a threshold screen, and recall of a top-blocks screen."""
import sys, time, numpy as np, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
head = lm.lm_head; V = head.weight.shape[0]
H = mx.array(np.load('val/head_hidden.npy')).astype(mx.float32); N = H.shape[0]
M = 5.2983
w8 = head.weight.view(mx.uint8).reshape(V, 48, 64)            # bytes
s = head.scales.astype(mx.float32)[..., None]; b = head.biases.astype(mx.float32)[..., None]
def logits(Wfn, chunk=32768):
    outs = []
    for a in range(0, V, chunk):
        W = Wfn(a, min(a + chunk, V)).reshape(-1, 3072)
        o = H @ W.T; mx.eval(o); outs.append(o)
    return mx.concatenate(outs, axis=1)
exact_w = lambda a, e: s[a:e] * w8[a:e].astype(mx.float32) + b[a:e]
def plane(bits):
    sh = 8 - bits; mid = (2 ** sh - 1) / 2
    return lambda a, e: s[a:e] * ((w8[a:e] >> sh) << sh).astype(mx.float32) + b[a:e] + mid * s[a:e]
def onebit(group):
    # sign of (w - mean) per group of `group` weights, least-squares amplitude
    def f(a, e):
        w = (s[a:e] * w8[a:e].astype(mx.float32) + b[a:e]).reshape(e - a, 3072 // group, group)
        mu = w.mean(axis=-1, keepdims=True); d = w - mu
        alpha = mx.abs(d).mean(axis=-1, keepdims=True)
        return mu + alpha * mx.where(d >= 0, 1.0, -1.0)
    return f
t = time.perf_counter(); L = logits(exact_w); mx.eval(L); Ln = np.array(L); print(f'exact logits {Ln.shape} in {time.perf_counter()-t:.1f}s')
ref = np.array(lm._project_logits(H[:4][None].astype(mx.bfloat16))[0]); print('max |matmul - head kernel| on 4 rows:', float(np.abs(ref - Ln[:4]).max()))
lmax = Ln.max(axis=1, keepdims=True); S = Ln >= lmax - M
print(f'true min-p support: median {np.median(S.sum(1)):.0f} mean {S.sum(1).mean():.1f} max {S.sum(1).max()}')
for T in (7.3, 9.3, 11.3, 13.3, 17.3, 20.3):
    c = (Ln >= lmax - T).sum(1)
    print(f'  tokens within {T:5.1f} of max: median {np.median(c):7.0f} mean {c.mean():9.1f} p90 {np.percentile(c,90):8.0f} p99 {np.percentile(c,99):8.0f} max {c.max()}')
print(f'logit spread: max - mean = {float((lmax[:,0] - Ln.mean(1)).mean()):.2f} (min {float((lmax[:,0] - Ln.mean(1)).min()):.2f}), std over vocab {float(Ln.std(1).mean()):.2f}')
for bits in (4, 3, 2):
    P = np.array(logits(plane(bits))); E = P - Ln
    sig = E.std(); mx_e = np.abs(E).max(); pmax = P.max(axis=1, keepdims=True)
    print(f'{bits}-bit plane: error std {sig:.4f}, mean|e| {np.abs(E).mean():.4f}, max|e| {mx_e:.4f} ({mx_e/sig:.1f} sigma), per-position max|e| p50 {np.median(np.abs(E).max(1)):.3f}')
    # error on the tokens that matter (true support) and worst needed margin: max over S of (pmax - M - P_i)
    need = ((pmax - M) - P)[S].max()
    print(f'   margin actually needed (max over support of Pmax - M - P_i): {need:.4f}')
    for delta in (2 * 6 * sig, 2 * 10 * sig, 2 * 15 * sig):
        C = P >= pmax - M - delta; cnt = C.sum(1); ok = bool((C | ~S).all())
        print(f'   delta {delta:6.2f}: candidates median {np.median(cnt):7.0f} mean {cnt.mean():9.1f} p99 {np.percentile(cnt,99):8.0f} max {cnt.max():7d}  contains support: {ok}')
    del P, E
# top-blocks screen for the draft head
def soft(z):
    z = z - z.max(axis=1, keepdims=True); p = np.exp(z) * (z >= -M); return p / p.sum(axis=1, keepdims=True)
qf = soft(Ln)
for name, fn in (('1-bit g64', onebit(64)), ('1-bit g256', onebit(256)), ('1-bit g768', onebit(768)), ('2-bit plane', plane(2))):
    P = np.array(logits(fn)); E = P - Ln
    for blk, nb in ((128, 32), (128, 16), (64, 64), (256, 16)):
        bm = P.reshape(N, V // blk, blk).max(axis=2); top = np.argpartition(-bm, nb - 1, axis=1)[:, :nb]
        cand = np.zeros((N, V // blk), bool); np.put_along_axis(cand, top, True, axis=1); cand = np.repeat(cand, blk, axis=1)
        top1 = Ln.argmax(1); r1 = cand[np.arange(N), top1].mean()
        rs = (cand & S).sum() / S.sum()
        z = np.where(cand, Ln, -np.inf); qs = soft(z); ov = np.minimum(qf, qs).sum(1)
        print(f'{name:12s} err std {E.std():.3f} | blocks {blk}x{nb} ({blk*nb} cand): top-1 recall {r1*100:6.2f}%  support recall {rs*100:6.2f}%  overlap(q_full, q_screen) mean {ov.mean():.4f} min {ov.min():.3f}')
    del P, E
