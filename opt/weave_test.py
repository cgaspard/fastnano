#!/usr/bin/env python3
"""Does weaving two independent dependent-chains (via mx.depends) into shared stages cut GPU time?"""
import os, sys, time, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
print(mx.depends.__doc__)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
from omlx.patches.mistral_large5 import moe as MOE
moes = [l.mlp for l in lm.model.layers if isinstance(l.mlp, MOE.MistralLatentMoE)]
x0 = mx.random.normal((1, 2, 3072)).astype(mx.bfloat16); mx.eval(x0)

def dep(a, d):
    return mx.depends([a], [d])[0]

def chains(kind, n, weave):
    """two chains A and B of n dependent steps each"""
    a = x0; b = x0 * 1.0001
    outs = []
    for i in range(n):
        ma, mb = moes[(2 * i) % len(moes)], moes[(2 * i + 1) % len(moes)]
        if kind == 'big':      # 12.6 MB matmul pairs
            fa = lambda m, v: m.shared_experts.w2(m.shared_experts.w1(v)) if False else m.shared_experts.w1(v)[..., :3072]
        elif kind == 'small':  # tiny elementwise op
            fa = lambda m, v: v * 1.01 + 0.5
        elif kind == 'mid':    # 1.6 MB router matmul + tiny tail
            fa = lambda m, v: mx.concatenate([m.gate(v)] * 6, axis=-1)
        if weave and i > 0:
            a_in = dep(a, b)   # A_i is visited after B_{i-1}, without reading it
        else:
            a_in = a
        a = fa(ma, a_in); b = fa(mb, b)
    return a, b

def timeit(kind, n, weave, reps=30):
    a, b = chains(kind, n, weave); mx.eval(a, b)
    best = 1e9
    for _ in range(4):
        t0 = time.perf_counter(); outs = []
        for _ in range(reps):
            a, b = chains(kind, n, weave); outs += [a, b]; mx.async_eval(a, b)
        mx.eval(outs)
        best = min(best, (time.perf_counter() - t0) / reps * 1e6)
    return best

for kind in ('small', 'mid', 'big'):
    for n in (16,):
        t_seq = timeit(kind, n, False); t_wv = timeit(kind, n, True)
        a, b = chains(kind, n, False); c, d = chains(kind, n, True)
        same = bool(mx.all(a == c).item()) and bool(mx.all(b == d).item())
        print(f'{kind:6s} 2 chains x {n} steps: sequential {t_seq:7.1f} us, woven {t_wv:7.1f} us  -> {(t_seq - t_wv) / n:5.1f} us saved per hidden step; identical outputs: {same}', flush=True)
