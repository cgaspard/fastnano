#!/usr/bin/env python3
"""Where does the host time of building one verify pass go? (armed, n_confirmed=1, like the server)"""
import sys, time, cProfile, pstats, io, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
print('model type', type(model).__name__, 'drafter', bg._drafter_for(model), bg._drafter_for(lm), 'capture ids', bg._drafter_capture_ids(lm), 'drafts_before_commit', bg._drafts_before_commit(lm), 'row_exact', bg._row_exact_verify(lm))
ids = np.load('val/gen_story.npy').tolist()
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits)
def one(rows, pos):
    toks = mx.array([ids[pos:pos + rows]])
    return bg._call_backbone_captured(lm, toks, cache, n_confirmed=1)
pos = 256
for rows in (1, 2, 3):
    for _ in range(4):
        r = one(rows, pos); mx.eval(r[0]); pos += rows
    ts = []
    for _ in range(20):
        t = time.perf_counter(); r = one(rows, pos); ts.append(time.perf_counter() - t); mx.eval(r[0]); pos += rows
    print(f'rows={rows}: build {np.median(ts)*1e3:.2f} ms (min {min(ts)*1e3:.2f}); gdn_states entries {len(r[2]) if r[2] else None}; entry kind {r[2][0][0] if r[2] and isinstance(r[2][0][0], str) else type(r[2][0]).__name__ if r[2] else None}')
pr = cProfile.Profile()
for _ in range(30):
    pr.enable(); r = one(3, pos); pr.disable(); mx.eval(r[0]); pos += 3
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(45); print(s.getvalue()[:9000])
# cache object anatomy
import collections
kinds = collections.Counter(type(c).__name__ for c in cache); print(kinds)
for c in cache:
    if type(c).__name__ != 'ArraysCache':
        leaves = getattr(c, 'caches', None) or [c]
        for l in leaves: print(type(l).__name__, {k: (tuple(v.shape), str(v.dtype)) if hasattr(v, 'shape') else v for k, v in l.__dict__.items()})
        break
for c in cache:
    if type(c).__name__ == 'ArraysCache':
        print('ArraysCache', {k: ([tuple(x.shape) for x in v] if isinstance(v, list) else v) for k, v in c.__dict__.items()}); break
