#!/usr/bin/env python3
"""Compact draft draw vs the dense route (draft_logits -> log-softmax -> min-p support): candidates, order,
probabilities, and serial time.  usage: test_compact_draw.py MODEL"""
import os, sys, time, math, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from fastnano import draft as FD, minp as FM, topk as TK
H = np.load(OPT + '/val/mtp_hidden.npy'); P = FM._Params(0.005, 1.0)
bad_ids = 0; worst = 0.0; n = 0; diff_support = 0; ties = 0
for i in range(0, 1006, 2):
    h = mx.array(H[i]).astype(mx.bfloat16 if i % 4 else mx.float32)
    lg = FD.draft_logits(head, h).reshape(1, -1); lp = bg._logprobs(lg); ids0, lq0, _ = FM.support(lp, P)
    ids1, vals1 = FD.top_candidates(head, h); tok, idsf, lq1 = FD._draw(0.005, 1.0)(ids1, vals1)
    mx.eval(ids0, lq0, ids1, lq1, vals1)
    a, b = np.array(ids0).reshape(-1), np.array(ids1).reshape(-1); q0, q1 = np.array(lq0).reshape(-1), np.array(lq1).reshape(-1); n += 1
    v = np.array(vals1).reshape(-1); ties += int((np.diff(v) == 0).any())
    if not np.array_equal(a, b): bad_ids += 1
    f0, f1 = np.isfinite(q0), np.isfinite(q1)
    if not np.array_equal(f0, f1): diff_support += 1
    both = f0 & f1
    if both.any(): worst = max(worst, float(np.abs(q0[both] - q1[both]).max()))
print(f'{n} states: candidate ids/order differ in {bad_ids}; kept sets differ in {diff_support}; max |d log q| on kept candidates {worst:.2e}; states with tied candidate logits {ties}')
xs = [mx.array(H[i]).astype(mx.bfloat16) for i in range(0, 640, 10)]; mx.eval(xs)
zero = lambda dep: (dep.reshape(-1)[:1] > 0).astype(mx.bfloat16) * 0
def timeit(step, n=len(xs), reps=12):
    def chain():
        dep = mx.zeros((1,), dtype=mx.float32)
        for i in range(n): dep = step(i, dep)
        return dep
    mx.eval(chain()); best = 1e9
    for _ in range(reps):
        g = chain(); t0 = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t0)
    return best / n * 1e6
base = timeit(lambda i, dep: (xs[i] + zero(dep))[:1].astype(mx.float32))
def dense(i, dep):
    lg = FD.draft_logits(head, xs[i] + zero(dep)).reshape(1, -1); lp = bg._logprobs(lg)
    tok, ids, lq = FM._compiled("draft", 0.005, 1.0)(lp); return tok.astype(mx.float32)
def compact(i, dep, parts=None):
    tok, ids, lq = FD.draw(head, xs[i] + zero(dep), 0.005, 1.0); return tok.astype(mx.float32)
for rnd in range(2):
    td = timeit(dense) - base; out = [f'dense route {td:.1f} us']
    for parts in (8, 16, 32):
        FD.CPARTS = parts; out.append(f'compact (refine split {parts}) {timeit(compact) - base:.1f} us')
    print('draft head + draw, serial: ' + ' | '.join(out), flush=True)
