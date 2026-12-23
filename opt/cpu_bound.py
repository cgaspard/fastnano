#!/usr/bin/env python3
"""Is the decode pass CPU-bound? Thread CPU time vs wall time for graph build and eval; op count via dot export."""
import sys, time, io, re, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
tok = mx.array([[7]])
cache = lm.make_cache(); mx.eval(lm(mx.random.randint(1000, 200000, (1, 64)), cache=cache).logits)
for _ in range(8): mx.eval(lm(tok, cache=cache).logits)
n = 100; wb = we = cb = ce = 0.0
for _ in range(n):
    w0 = time.perf_counter(); c0 = time.thread_time()
    out = lm(tok, cache=cache)
    w1 = time.perf_counter(); c1 = time.thread_time()
    mx.eval(out.logits)
    w2 = time.perf_counter(); c2 = time.thread_time()
    wb += w1 - w0; we += w2 - w1; cb += c1 - c0; ce += c2 - c1
print(f'graph build: wall {wb/n*1e3:.3f} ms, thread cpu {cb/n*1e3:.3f} ms')
print(f'eval:        wall {we/n*1e3:.3f} ms, thread cpu {ce/n*1e3:.3f} ms')
import resource
r0 = resource.getrusage(resource.RUSAGE_SELF); w0 = time.perf_counter()
for _ in range(n): mx.eval(lm(tok, cache=cache).logits)
r1 = resource.getrusage(resource.RUSAGE_SELF); w1 = time.perf_counter()
print(f'process cpu per pass: user {(r1.ru_utime-r0.ru_utime)/n*1e3:.3f} ms, sys {(r1.ru_stime-r0.ru_stime)/n*1e3:.3f} ms, wall {(w1-w0)/n*1e3:.3f} ms')
out = lm(tok, cache=cache)
try:
    import tempfile, os
    f = os.path.join(tempfile.gettempdir(), 'g.dot'); mx.export_to_dot(f, out.logits)
    s = open(f).read(); nodes = re.findall(r'label ="([A-Za-z0-9_]+)"', s)
    from collections import Counter
    c = Counter(nodes); print('ops in graph:', len(nodes)); print(c.most_common(40))
except Exception as ex:
    print('dot export failed', ex)
mx.eval(out.logits)
