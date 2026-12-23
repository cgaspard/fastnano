#!/usr/bin/env python3
"""Prompt processing speed by chunk size on the real 11.7k-token prompt (interleaved rounds, fresh cache each time).
usage: prefill_chunks.py MODEL [chunk sizes...]"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay
if os.environ.get('OVERLAY', '1') == '1': overlay.install(lm, verbose=False)
tr = open(os.path.expanduser('~/models/mistral-5-nano/tests/incident.txt')).read()
long_prompt = "\n\n".join(f"--- DAY {d} ---\n" + tr.replace("Lakeview", f"Lakeview (day {d})") for d in range(1, 5)) + \
  "\n\nOn day 3, what time was the first event involving the stage riser? Answer in one sentence."
ids = LB.encode(proc, long_prompt); n = len(ids); x = mx.array([ids]); mx.eval(x)
chunks = [int(c) for c in sys.argv[2:]] or [2048, 4096, 8192]
def flat(xs):
    r = []
    for v in xs:
        if isinstance(v, (list, tuple)): r.extend(flat(v))
        elif v is not None: r.append(v)
    return r
def run(chunk):
    cache = lm.make_cache(); t0 = time.perf_counter()
    for i in range(0, n, chunk):
        out = lm(x[:, i:i + chunk], cache=cache, skip_logits=True)
        mx.eval(out.logits, flat([c.state for c in cache]))
    dt = time.perf_counter() - t0; peak = mx.get_peak_memory() / 1e9
    del cache; mx.clear_cache(); mx.reset_peak_memory()
    return n / dt, peak
run(2048); res = {}
for rnd in range(int(os.environ.get('ROUNDS', 4))):
    for c in (chunks if rnd % 2 == 0 else chunks[::-1]):
        r, peak = run(c); res.setdefault(c, []).append(r); res.setdefault(('peak', c), peak)
print(f'{n} prompt tokens')
for c in chunks:
    v = np.array(res[c]); print(f'  chunk {c:6d}: best {v.max():7.0f}  median {np.median(v):7.0f} tok/s   ({" ".join(f"{a:.0f}" for a in v)})   peak memory {res[("peak", c)]:.1f} GB')
