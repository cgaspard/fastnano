#!/usr/bin/env python3
"""What is one small dispatch worth inside the real pass? Remove router tail ops (wrong output, same big ops) and time."""
import os, sys, time, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as MOE
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay; overlay.install(lm, verbose=False)
ids = np.load(HERE + '/val/gen_story.npy').tolist()
ROWS = int(os.environ.get('ROWS', '2'))
orig_route = MOE.MistralLatentMoE._route
MODE = {'v': 0}
CONST = {}

def route(self, x):
    v = MODE['v']
    if v == 0:
        return orig_route(self, x)
    if v == 1:      # no renormalisation: -2 dispatches (Sum, scale)
        scores, neg_keys = MOE._route_scores(self.gate(x), self.router_biases, self.scoring_func == "sigmoid", self.router_bias_space == "logit")
        inds = mx.argpartition(neg_keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        return inds, mx.take_along_axis(scores, inds, axis=-1)
    key = (id(self), x.shape[:2])
    if key not in CONST:
        i, w = orig_route(self, x); mx.eval(i, w); CONST[key] = (i, w)
    i, w = CONST[key]
    if v == 2:      # gate QMM + one tiny op: -4 dispatches
        return i, w + 0 * self.gate(x)[..., :10].astype(mx.float32)
    return i, w     # v == 3: no router at all (-5 dispatches and the gate QMM)

MOE.MistralLatentMoE._route = route

def reset():
    for l in lm.model.layers:
        for k in [k for k in l.__dict__ if k.startswith('_gdp_block_')]:
            object.__delattr__(l, k)

def bench(n=40):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits)
    pos = 256
    def one():
        nonlocal pos
        toks = mx.array([ids[pos:pos + ROWS]]); pos += ROWS
        return bg._call_backbone_captured(lm, toks, cache, n_confirmed=1)
    for _ in range(6):
        r = one(); mx.eval(r[0], r[1])
    t0 = time.perf_counter(); outs = []
    for _ in range(n):
        r = one(); mx.async_eval(r[0], r[1]); outs.append(r[0])
    mx.eval(outs[-1])
    return (time.perf_counter() - t0) / n * 1e3

names = {0: 'stock router', 1: 'no renorm (-2 dispatches x28)', 2: 'gate + 1 op (-4 x28)', 3: 'no router (-5 and the gate matmul)'}
res = {v: [] for v in names}
for rnd in range(3):
    for v in names:
        MODE['v'] = v; reset(); res[v].append(bench())
for v in names:
    print(f'{names[v]:40s} {min(res[v]):6.2f} ms/pass   ({", ".join(f"{x:.2f}" for x in res[v])})   delta {min(res[v]) - min(res[0]):+.2f}')
