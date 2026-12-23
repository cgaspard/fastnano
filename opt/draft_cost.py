#!/usr/bin/env python3
"""GPU-bound cost of each part of the MTP draft chain (pipelined, each iteration depends on the previous one)."""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
from omlx.utils.sampling import make_sampler
from fastnano import overlay, draft as FD
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
overlay.install(lm, verbose=False); FD.install(lm)
H = np.load('val/head_hidden.npy'); sampler = make_sampler(temp=1.0, top_p=1.0, min_p=0.005, top_k=0)
print('mtp cache:', [type(c).__name__ for c in lm.make_mtp_cache()], ' mtp module layers:', len(lm.mtp.layers), ' sampler has sample_with_logprobs:', hasattr(sampler, 'sample_with_logprobs'))
def run(stage, n_fold, h2, iters=80):
    FD.state['enabled'] = h2
    cache = lm.make_mtp_cache()
    # history
    hist = mx.array(H[:64])[None].astype(mx.bfloat16)
    out = lm.mtp_forward(hist, mx.array([list(range(1000, 1064))]), cache, return_hidden=True, logits_keep=1); mx.eval(out[0])
    base = int(cache[0].offset) if hasattr(cache[0], 'offset') else None
    dep = mx.zeros((1,), dtype=mx.uint32); outs = []
    t0 = None
    for i in range(iters + 8):
        if i == 8: mx.eval(dep); t0 = time.perf_counter()
        if base is not None: bg._mtp_head_trim_to(cache, base)
        hrows = (mx.array(H[100 + i: 100 + i + n_fold])[None]).astype(mx.bfloat16)
        toks = (mx.array([[2000 + j for j in range(n_fold)]], dtype=mx.uint32) + (dep * 0).reshape(1, 1))
        if stage == 'fold':
            logits, hh = None, lm.mtp(lm.model.embed_tokens(toks), hrows, cache=cache); dep = (hh[0, -1, :1] > 1e9).astype(mx.uint32)
        else:
            logits, hh = lm.mtp_forward(hrows, toks, cache, return_hidden=True, logits_keep=1)
            if stage == 'fold+head':
                dep = (logits[0, -1, :1] > 1e9).astype(mx.uint32)
            else:
                lp = bg._logprobs(logits[:, -1, :]); tok, acc = bg._sample_draft_with_logprobs(sampler, lp); tok = bg._ensure_uint32(tok)
                if stage == 'fold+head+sample':
                    dep = tok * 0 + (acc[0, :1] > 1e9).astype(mx.uint32)
                else:
                    mx.async_eval(tok, hh[:, -1:])
                    if stage == '+block2':
                        h2_ = lm.mtp(lm.model.embed_tokens(tok.reshape(1, 1)), hh[:, -1:], cache=cache); dep = (h2_[0, -1, :1] > 1e9).astype(mx.uint32) + (acc[0, :1] > 1e9).astype(mx.uint32)
                    else:
                        lg2, hh2 = lm.mtp_forward(hh[:, -1:], tok.reshape(1, 1), cache, return_hidden=True)
                        if stage == '+block2+head2':
                            dep = (lg2[0, -1, :1] > 1e9).astype(mx.uint32) + (acc[0, :1] > 1e9).astype(mx.uint32)
                        else:
                            lp2 = bg._logprobs(lg2[:, -1, :]); tok2, acc2 = bg._sample_draft_with_logprobs(sampler, lp2)
                            dep = bg._ensure_uint32(tok2) * 0 + (acc2[0, :1] > 1e9).astype(mx.uint32) + (acc[0, :1] > 1e9).astype(mx.uint32)
        mx.async_eval(dep)
    mx.eval(dep)
    return (time.perf_counter() - t0) / iters * 1e3
stages = ['fold', 'fold+head', 'fold+head+sample', '+block2', '+block2+head2', '+block2+head2+sample2']
for h2 in (False, True):
    for n_fold in (1, 2):
        res = {s: min(run(s, n_fold, h2) for _ in range(3)) for s in stages}
        print(f"draft head {'screened' if h2 else 'stock q4'}, fold rows {n_fold}: " + '  '.join(f'{s} {res[s]:.2f}' for s in stages), flush=True)
