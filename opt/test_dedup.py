#!/usr/bin/env python3
"""relu2_mask_dd (one read per distinct expert) must equal relu2_mask bit for bit; also report the read savings."""
import os, sys, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as M, language as L
from fastnano import kernels as K
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load(HERE + '/val/gen_story.npy').tolist()[:300] + np.load(HERE + '/val/gen_code.npy').tolist()[:300]
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:64]]), cache=cache).logits)
def plain(self, streams, cache, sink):
    y, _ = self._forward(streams, None, cache, None, sink); return y
L.MistralLarge5DecoderLayer._verify_gdp = plain
cap = []
orig = M.SwitchClampedReLU2MLP.__call__
def spy(self, x, indices, scores=None, weighted_sum=False):
    cap.append((self, x, indices)); return orig(self, x, indices, scores=scores, weighted_sum=weighted_sum)
M.SwitchClampedReLU2MLP.__call__ = spy
pos = 64
for T in (2, 3, 4, 2, 3, 1, 2, 4, 2, 3) * 4:
    mx.eval(lm(mx.array([ids[pos:pos + T]]), cache=cache).logits); pos += T
M.SwitchClampedReLU2MLP.__call__ = orig
print(f'{len(cap)} switch calls captured')
tot = badh = badm = 0; slots = uniq = 0
by_rows = {}
for sw, x, idx in cap:
    T = x.shape[1]
    h0, m0 = K.relu2_mask(x, sw.w1.weight, sw.w1.scales, idx, sw.clamp_scale)
    h1, m1 = K.relu2_mask_dd(x, sw.w1.weight, sw.w1.scales, idx, sw.clamp_scale)
    a, b = np.asarray(h0.astype(mx.float32)).view(np.uint32), np.asarray(h1.astype(mx.float32)).view(np.uint32)
    tot += a.size; badh += int((a != b).sum()); badm += int((np.asarray(m0) != np.asarray(m1)).sum())
    ii = np.asarray(idx).reshape(-1)
    r = by_rows.setdefault(T, [0, 0]); r[0] += ii.size; r[1] += len(set(ii.tolist()))
print(f'hidden values compared: {tot}; differing: {badh}; mask words differing: {badm}')
for T, (s, u) in sorted(by_rows.items()):
    print(f'  rows={T}: distinct experts {u}/{s} slots -> {100 * (1 - u / s):.1f}% fewer weight reads')
