#!/usr/bin/env python3
"""Compare an MLX-runtime model against llama.cpp reference log-probs (teacher-forced).
Reports top-1 agreement, mean |d logprob| on reference top-k, and KL(ref || test) restricted to the reference top-40 (+ tail bucket)."""
import json, sys, time, argparse, math
import numpy as np
import mlx.core as mx
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--ref', default='ref_llamacpp.json')
ap.add_argument('--mode', default='batch', help='batch | decode | chunkN'); ap.add_argument('--save', default='')
a = ap.parse_args()
def compare(ref_top, lp_fn, label):
    agree = n = 0; kls = []; dl = []; dnll = []
    for i, top in enumerate(ref_top):
        ids = np.array([t[0] for t in top]); rl = np.array([t[1] for t in top], dtype=np.float64)
        tl = lp_fn(i, ids).astype(np.float64)
        rp = np.exp(rl); tp = np.exp(tl)
        rt = max(1 - rp.sum(), 1e-12); tt = max(1 - tp.sum(), 1e-12)
        kl = float((rp * (rl - tl)).sum() + rt * (math.log(rt) - math.log(tt)))
        kls.append(kl); dl.append(np.abs(rl - tl)[rp > 0.01].mean() if (rp > 0.01).any() else 0.0)
        agree += int(lp_fn(i, None) == ids[0]); n += 1
    kls = np.array(kls)
    print(f'{label}: n={n} top1 agree {100*agree/n:.2f}%  KL mean {kls.mean():.2e} median {np.median(kls):.2e} p99 {np.quantile(kls, .99):.2e} max {kls.max():.2e}'
          f'  mean|dlogp| (p>1%) {np.mean(dl):.4f}', flush=True)
    return kls
ref = json.load(open(a.ref)); ids = ref['ids']; pos = ref['pos']; T = max(pos) + 1
if a.model == 'self':   # llama.cpp batch vs llama.cpp decode
    r2 = json.load(open('ref_llamacpp_batch.json')); m = {p: dict(t) for p, t in zip(ref['pos'], ref['top'])}
    def lp_fn(i, q):
        d = m[r2['pos'][i]]
        if q is None: return max(d, key=d.get)
        return np.array([d.get(int(x), -30.0) for x in q])
    compare(r2['top'], lp_fn, 'llama.cpp batch-path vs llama.cpp decode-path'); sys.exit()
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(a.model, load_mtp=False, load_vision=False); lm = model.language_model
x = mx.array([ids[:T]])
t = time.perf_counter()
cache = lm.make_cache()
if a.mode == 'batch':
    logits = lm(x, cache=cache).logits
elif a.mode.startswith('chunk'):
    c = int(a.mode[5:]); logits = mx.concatenate([lm(x[:, i:i + c], cache=cache).logits for i in range(0, T, c)], axis=1)
else:
    outs = []
    for i in range(T):
        o = lm(x[:, i:i + 1], cache=cache).logits; mx.eval(o); outs.append(o)
    logits = mx.concatenate(outs, axis=1)
lp = logits[0].astype(mx.float32); lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
top1 = mx.argmax(lp, axis=-1); mx.eval(lp, top1)
print(f'forward {a.mode}: {T} tokens in {time.perf_counter()-t:.2f}s')
lpn = np.array(lp[np.array(pos) - 1] if False else lp); top1 = np.array(top1)
# logits at index p-1 predict token p
def lp_fn(i, q):
    p = pos[i]
    if q is None: return int(top1[p - 1])
    return lpn[p - 1][q]
kls = compare(ref['top'], lp_fn, f'{a.model.rstrip("/").split("/")[-1]} [{a.mode}] vs llama.cpp decode-path')
nll = -np.mean([lpn[p - 1][ids[p]] for p in pos]); print(f'  NLL on actual tokens {nll:.5f}  PPL {math.exp(nll):.4f}')
rnll = []
for p, top in zip(pos, ref['top']):
    d = dict(top)
    if ids[p] in d: rnll.append((d[ids[p]], lpn[p - 1][ids[p]]))
rnll = np.array(rnll); print(f'  on {len(rnll)} positions where actual token is in ref top-40: ref NLL {-rnll[:,0].mean():.5f}  test NLL {-rnll[:,1].mean():.5f}')
if a.save: np.save(a.save, lpn[np.array(pos) - 1].astype(np.float16))
