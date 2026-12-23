#!/usr/bin/env python3
"""Check that the sparse min-p support reproduces the dense sampler distribution, and time dense vs sparse verification."""
import sys, time, math, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.utils.sampling import make_sampler, fused_topk_logprobs
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from fastnano import minp
V = 262144
sampler = make_sampler(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
print('eligible', minp._eligible(sampler), 'stock sparse_top_k', bg._sparse_top_k(sampler))
rng = np.random.default_rng(0)
def fake_logits(rows, peak):
    z = rng.normal(0, 2.5, (rows, V)).astype(np.float32)
    for r in range(rows):
        n = int(rng.integers(1, 40)); idx = rng.integers(0, V, n)
        z[r, idx] += peak - rng.exponential(2.0, n).astype(np.float32)
    return mx.array(z)
worst = 0.0; nexact = 0; tot = 0; sizes = []
for trial in range(40):
    rows = fake_logits(3, peak=float(rng.uniform(8, 25)))
    lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
    dense = sampler._mtp_sampling_logits(lp).astype(mx.float32); dense = dense - mx.logsumexp(dense, axis=-1, keepdims=True)
    ids, logp, exact = minp.support(lp, sampler)
    pd = np.exp(np.array(dense)); ps = np.exp(np.array(logp)); idn = np.array(ids)
    for r in range(3):
        tot += 1
        full = np.zeros(V, np.float64); full[idn[r]] = ps[r]
        sup = int((pd[r] > 0).sum()); sizes.append(sup)
        if bool(exact.item()) or sup <= minp.K:
            nexact += 1; worst = max(worst, float(np.abs(full - pd[r]).max()))
            assert set(np.nonzero(pd[r])[0]) == set(idn[r][ps[r] > 0]), 'support mismatch'
print(f'rows {tot}, comparable {nexact}, support size max {max(sizes)}, max |p_sparse - p_dense| = {worst:.3g}')
# exact flag must be false when the support exceeds K
z = np.full((1, V), -20.0, np.float32); z[0, :200] = 5.0
lp = mx.array(z); lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
print('flat-200 support -> exact flag', bool(minp.support(lp, sampler)[2].item()), '(must be False)')
# timing: dense vs sparse verify packets, k drafts
for k in (1, 2, 3):
    rows = fake_logits(k + 1, 18.0); mx.eval(rows)
    dlog = fake_logits(k, 16.0); dlp = dlog - mx.logsumexp(dlog, axis=-1, keepdims=True)
    toks, dens = sampler.sample_with_logprobs(dlp); mx.eval(toks, dens)
    drafts = toks.astype(mx.uint32); q_dense = [dens[i] for i in range(k)]
    sp = [minp._sample_draft_sparse(sampler, dlp[i:i+1], 64) for i in range(k)]
    q_sparse = bg.SparseDraftQ(mx.stack([s[1] for s in sp]), mx.stack([s[2].squeeze(0) for s in sp]), V); mx.eval(q_sparse.ids, q_sparse.logq)
    def run(fn, q, n=60):
        ts = []
        for i in range(n):
            r2 = rows + 0.0; mx.eval(r2)
            t = time.perf_counter(); lp = r2 - mx.logsumexp(r2, axis=-1, keepdims=True); out = fn(sampler, lp, drafts, q); mx.eval(out); ts.append(time.perf_counter() - t)
        return np.percentile(ts, 25) * 1e3
    d = run(minp._ORIG.get('_verify_stochastic', bg._verify_stochastic), q_dense); s = run(minp._verify_stochastic, q_sparse); s2 = run(minp._verify_stochastic, q_dense)
    # draft sampling
    def rund(fn, n=60):
        ts = []
        for i in range(n):
            l2 = dlog[:1] + 0.0; mx.eval(l2)
            t = time.perf_counter(); lp = l2 - mx.logsumexp(l2, axis=-1, keepdims=True); out = fn(lp); mx.eval(*out); ts.append(time.perf_counter() - t)
        return np.percentile(ts, 25) * 1e3
    dd = rund(lambda lp: sampler.sample_with_logprobs(lp)); ds = rund(lambda lp: minp._sample_draft_sparse(sampler, lp, 64))
    print(f'k={k}: verify dense {d:.3f} ms  sparse(q sparse) {s:.3f} ms  sparse(q dense) {s2:.3f} ms | draft sample dense {dd:.3f} ms sparse {ds:.3f} ms')
