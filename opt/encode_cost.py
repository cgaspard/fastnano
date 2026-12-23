#!/usr/bin/env python3
"""Host cost of one verify pass: graph build, submit (encode) wall vs CPU time, GPU tail, and primitive count."""
import os, sys, time, re, tempfile, collections, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
if os.environ.get('OVERLAY', '0') == '1':
    from fastnano import overlay; overlay.install(lm, verbose=False)
ids = np.load(HERE + '/val/gen_story.npy').tolist()
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits)
pos = 256
def one(rows):
    global pos
    toks = mx.array([ids[pos:pos + rows]]); pos += rows
    return bg._call_backbone_captured(lm, toks, cache, n_confirmed=1)
for rows in (2, 3):
    for _ in range(5):
        r = one(rows); mx.eval(r[0], r[1])
    B, Bc, S, Sc, W = [], [], [], [], []
    for _ in range(25):
        t0 = time.perf_counter(); c0 = time.thread_time()
        r = one(rows)
        t1 = time.perf_counter(); c1 = time.thread_time()
        mx.async_eval(r[0], r[1])
        t2 = time.perf_counter(); c2 = time.thread_time()
        mx.eval(r[0], r[1])
        t3 = time.perf_counter()
        B.append(t1 - t0); Bc.append(c1 - c0); S.append(t2 - t1); Sc.append(c2 - c1); W.append(t3 - t2)
    med = lambda x: np.median(x) * 1e3
    print(f'rows={rows}: build {med(B):.2f} ms (cpu {med(Bc):.2f}) | submit {med(S):.2f} ms (cpu {med(Sc):.2f}) | tail wait {med(W):.2f} ms | total {med(B)+med(S)+med(W):.2f}', flush=True)
    r = one(rows)
    f = tempfile.mktemp(suffix='.dot'); mx.export_to_dot(f, r[0], r[1]); txt = open(f).read(); os.remove(f); mx.eval(r[0], r[1])
    labels = re.findall(r'label ="([A-Za-z0-9_ ]+)"', txt)
    prims = [l for l in labels if not l.isdigit()]
    cnt = collections.Counter(prims)
    print(f'   graph: {len(prims)} primitives; top: ' + ', '.join(f'{k}={v}' for k, v in cnt.most_common(28)))
