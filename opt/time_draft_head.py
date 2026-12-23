#!/usr/bin/env python3
"""Serial time of the whole draft head (cast/planes + screen + select + refine) with the float and the popcount screen."""
import os, sys, time, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
from fastnano import draft as FD
H = np.load(OPT + '/val/mtp_hidden.npy'); xs = [mx.array(H[i]).astype(mx.bfloat16) for i in range(0, 640, 10)]; mx.eval(xs)
zero = lambda dep: (dep.reshape(-1)[:1] > 0).astype(mx.bfloat16) * 0          # a dependency that is 0 even when the value is -inf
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
for rnd in range(3):
    out = []
    for pop in (False, True):
        FD.state['pop'] = pop
        out.append(timeit(lambda i, dep: FD.draft_logits(head, xs[i] + zero(dep))[:1]) - base)
    print(f'draft head (cast/planes + screen + select + refine), serial: float screen {out[0]:.1f} us, popcount screen {out[1]:.1f} us', flush=True)
