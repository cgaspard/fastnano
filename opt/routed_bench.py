#!/usr/bin/env python3
"""Throughput of the routed-expert kernels alone (independent calls, GPU saturated), on inputs captured from a real pass."""
import os, sys, time, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as MOE, kernels as VK
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay, kernels as K
overlay.install(lm, verbose=False)
ids = np.load(HERE + '/val/gen_story.npy').tolist()
ROWS = int(os.environ.get('ROWS', '2'))
# capture (x, indices, scores) of every MoE layer for one real pass
cap = []
orig = MOE.SwitchClampedReLU2MLP.__call__
def spy(self, x, indices, scores=None, weighted_sum=False):
    cap.append((self, x, indices, scores)); return orig(self, x, indices, scores=scores, weighted_sum=weighted_sum)
MOE.SwitchClampedReLU2MLP.__call__ = spy
for l in lm.model.layers:
    for k in [k for k in l.__dict__ if k.startswith('_gdp_block_')]: object.__delattr__(l, k)
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits)
cap.clear()
r = lm(mx.array([ids[256:256 + ROWS]]), cache=cache); mx.eval(r.logits)
MOE.SwitchClampedReLU2MLP.__call__ = orig
items = []
for sw, x, idx, sc in cap:
    mx.eval(x, idx, sc); items.append((sw, x, idx, sc, overlay._W2T[id(sw)]))
print(f'{len(items)} MoE layers captured, rows={ROWS}, x {items[0][1].shape} {items[0][1].dtype}, idx {items[0][2].shape}')
hm = [K.relu2_mask(x, sw.w1.weight, sw.w1.scales, idx, sw.clamp_scale) for sw, x, idx, sc, t in items]
mx.eval(hm)
live = np.mean([float((np.asarray(h.astype(mx.float32)) != 0).mean()) for h, m in hm])
print(f'live hidden units: {live*100:.1f}%')

def timeit(fn, reps=40):
    outs = [fn(i) for i in range(len(items))]; mx.eval(outs)
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter(); outs = []
        for _ in range(reps):
            for i in range(len(items)): outs.append(fn(i))
        mx.async_eval(outs); mx.eval(outs)
        best = min(best, (time.perf_counter() - t0) / reps * 1e3)
    return best

w1_mb = ROWS * 10 * (4096 * 96 * 4 + 4096 * 24) / 1e6 * len(items)
def f_w1(i):
    sw, x, idx, sc, t = items[i]; return K.relu2_mask(x, sw.w1.weight, sw.w1.scales, idx, sw.clamp_scale)[0]
def f_w1_stock(i):
    sw, x, idx, sc, t = items[i]; return VK.mxfp4_relu2(mx.expand_dims(x, (-2, -3)), sw.w1.weight, sw.w1.scales, idx, sw.clamp_scale)
def f_w2(i):
    sw, x, idx, sc, t = items[i]; h, m = hm[i]; return K.w2t_sparse_v3(h, m, t[0], t[1], idx, sc, nb=4)
def f_w2_stock(i):
    sw, x, idx, sc, t = items[i]; h, m = hm[i]
    return VK.mxfp4_w2_weighted_sum(h.reshape(*idx.shape, 1, 4096), sw.w2.weight, sw.w2.scales, idx, sc)
def f_both(i):
    sw, x, idx, sc, t = items[i]; h, m = K.relu2_mask(x, sw.w1.weight, sw.w1.scales, idx, sw.clamp_scale)
    return K.w2t_sparse_v3(h, m, t[0], t[1], idx, sc, nb=4)
for name, fn, mb in (('w1 relu2 (fastnano)', f_w1, w1_mb), ('w1 relu2 (stock)', f_w1_stock, w1_mb), ('w2 sparse (fastnano)', f_w2, 0), ('w2 dense (stock)', f_w2_stock, w1_mb), ('w1 + w2 (fastnano)', f_both, 0)):
    try:
        t = timeit(fn)
        print(f'{name:24s} {t:6.3f} ms per pass ({t/len(items)*1e3:5.1f} us/layer)' + (f'   {mb:.0f} MB -> {mb/t:.0f} GB/s' if mb else ''), flush=True)
    except Exception as e:
        print(f'{name:24s} failed: {type(e).__name__}: {str(e)[:200]}')
