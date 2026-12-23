#!/usr/bin/env python3
"""Accuracy check of the fastnano decode path: teacher-forced over the llama.cpp reference text with the SAME multi-row
verify passes generation uses (2 and 3 rows), once with stock oMLX kernels and exact head, once with every fastnano
switch on (sparse expert down-projection, fused router, fused GDP front, screened output head). Each is compared with
the llama.cpp reference log-probs, and the two with each other.   python val/cmp_fast.py MODEL"""
import json, sys, os, math, time
import numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__)); OPT = os.path.dirname(HERE)
sys.path = [p for p in sys.path if os.path.abspath(p or '.') not in (HERE, OPT)]; sys.path.insert(0, OPT + '/..'); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
ref = json.load(open(HERE + '/ref_llamacpp.json')); ids = ref['ids']; pos = ref['pos']; T = max(pos) + 1
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay, head as FH
MIN_P = 0.005

def run(label, w2=False, router=False, gdpconv=False, head=False, rows=(2, 3)):
    overlay.install(lm, verbose=False); overlay.set_enabled(lm, sparse_w2=w2, router=router, gdpconv=gdpconv)
    FH.install(lm)
    cache = lm.make_cache(); rows_out = []; t0 = time.perf_counter()
    first = lm(mx.array([ids[:1]]), cache=cache).logits; mx.eval(first); rows_out.append(first[0])
    i = 1; n = 0
    while i < T:
        r = min(rows[n % len(rows)], T - i); n += 1
        if head: FH.set_margin(MIN_P)
        try:
            if r == 1 and rows == (1,):
                out = (lm(mx.array([ids[i:i + 1]]), cache=cache).logits,)
            else:
                out = bg._call_backbone_captured(lm, mx.array([ids[i:i + r]]), cache, n_confirmed=1)
        finally:
            if head: FH.set_margin(None)
        lg = out[0][0] if out[0].ndim == 3 else out[0]
        mx.eval(lg); rows_out.append(lg); i += r
    lp = mx.concatenate(rows_out, axis=0).astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True); mx.eval(lp)
    print(f'{label}: {T} tokens teacher-forced in {n} passes, {time.perf_counter() - t0:.1f}s', flush=True)
    return np.array(lp)

def vs_ref(lpn, label):
    agree = 0; kls = []; dl = []
    for p, top in zip(pos, ref['top']):
        q = np.array([t[0] for t in top]); rl = np.array([t[1] for t in top], dtype=np.float64)
        tl = lpn[p - 1][q].astype(np.float64); rp = np.exp(rl); tp = np.exp(tl)
        rt = max(1 - rp.sum(), 1e-12); tt = max(1 - tp.sum(), 1e-12)
        kls.append(float((rp * (rl - tl)).sum() + rt * (math.log(rt) - math.log(tt))))
        dl.append(np.abs(rl - tl)[rp > 0.01].mean() if (rp > 0.01).any() else 0.0)
        agree += int(int(np.argmax(lpn[p - 1])) == int(q[0]))
    kls = np.array(kls); nll = -np.mean([lpn[p - 1][ids[p]] for p in pos])
    print(f'{label} vs llama.cpp: n={len(pos)} top-1 agree {100 * agree / len(pos):.2f}%  KL mean {kls.mean():.2e} median {np.median(kls):.2e} '
          f'p99 {np.quantile(kls, .99):.2e}  mean|dlogp| (p>1%) {np.mean(dl):.4f}  NLL {nll:.5f}  PPL {math.exp(nll):.4f}', flush=True)

def pair(x_all, y_all, label):
    same_top = diff_sup = n_sup = sup_mismatch = 0; maxd = 0.0; kl = []
    for p in range(T):
        x, y = x_all[p].astype(np.float64), y_all[p].astype(np.float64)
        same_top += int(np.argmax(x) == np.argmax(y))
        sup = x >= x.max() + math.log(MIN_P); sup_y = y >= y.max() + math.log(MIN_P)
        sup_mismatch += int((sup != sup_y).any())
        d = np.abs(x[sup] - y[sup]); maxd = max(maxd, float(d.max())); n_sup += int(sup.sum()); diff_sup += int((d > 0).sum())
        px = np.exp(x[sup]); px /= px.sum(); py = np.exp(y[sup]); py /= py.sum(); kl.append(float((px * (np.log(px) - np.log(py))).sum()))
    kl = np.array(kl)
    print(f'{label}: same top-1 {100 * same_top / T:.2f}%  min-p support differs at {sup_mismatch}/{T} positions  support tokens with any '
          f'difference {diff_sup}/{n_sup}  max |dlogp| {maxd:.2e}  KL of sampling dist mean {kl.mean():.2e} median {np.median(kl):.2e} max {kl.max():.2e}', flush=True)

a = run('stock, verify passes of 2/3 rows'); vs_ref(a, 'stock oMLX kernels, exact head   ')
a1 = run('stock, plain 1-row decode', rows=(1,)); vs_ref(a1, 'stock, 1-row decode             ')
pair(a, a1, 'STOCK 2/3-row verify vs STOCK 1-row decode (the engine\'s own noise)')
a2 = run('stock, verify passes of 3/2 rows', rows=(3, 2)); pair(a, a2, 'STOCK 2/3-row vs STOCK 3/2-row grouping')
b1 = run('router + GDP front only', router=True, gdpconv=True); pair(a, b1, 'stock vs fused router + GDP front')
b3 = run('screened head only', head=True); pair(a, b3, 'stock vs screened head')
b2 = run('sparse expert down-projection only', w2=True); pair(a, b2, 'stock vs sparse expert down-projection')
b = run('fastnano, all on', w2=True, router=True, gdpconv=True, head=True); vs_ref(b, 'fastnano (all switches on)       ')
pair(a, b, 'stock vs fastnano (all on)')
