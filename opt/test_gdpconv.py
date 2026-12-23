#!/usr/bin/env python3
"""Bit-exactness of the fused GDP conv kernel against concatenate + conv1d + silu on real activations."""
import os, sys, numpy as np, mlx.core as mx, mlx.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import gdp as G
from fastnano import gdpconv as GC
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
ids = np.load(HERE + '/val/gen_story.npy').tolist()[:300] + np.load(HERE + '/val/gen_code.npy').tolist()[:300]
cap = []
orig = nn.Conv1d.__call__
def spy(self, x):
    cap.append((self, x)); return orig(self, x)
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:64]]), cache=cache).logits)
from omlx.patches.mistral_large5 import language as L
def plain(self, streams, cache, sink):                      # no compiled blocks: capture real arrays
    y, _ = self._forward(streams, None, cache, None, sink); return y
L.MistralLarge5DecoderLayer._verify_gdp = plain
nn.Conv1d.__call__ = spy
pos = 64
for T in (1, 2, 3, 2, 1, 4, 2, 2, 3, 1) * 6:
    mx.eval(lm(mx.array([ids[pos:pos + T]]), cache=cache).logits); pos += T
nn.Conv1d.__call__ = orig
c0, x0 = cap[0]
print(f'{len(cap)} conv calls; weight {c0.weight.shape} {c0.weight.dtype}; input {x0.shape} {x0.dtype}; stride {c0.stride} padding {c0.padding} groups {c0.groups}')
bits = lambda a: np.asarray(a.astype(mx.float32)).view(np.uint32)
tot = bad = badc = badg = 0
QD, KD, VD = 3072, 9216, 4608
for conv, cin in cap:
    C = cin.shape[-1]; T = cin.shape[1] - 3
    ref = nn.silu(orig(conv, cin))
    g_ref = mx.random.normal((1, T, 1536)).astype(mx.bfloat16)
    xfull = mx.concatenate([cin[:, 3:], g_ref], axis=-1)               # rows as the projection emits them
    cin2, q, k, v, gate = GC.conv_silu(cin[:, :3], xfull, conv.weight, QD, KD, VD)
    y = mx.concatenate([q, k, v], axis=-1)
    a, b = bits(ref), bits(y)
    tot += a.size; bad += int((a != b).sum())
    badc += int((bits(cin) != bits(cin2)).sum()); badg += int((bits(g_ref) != bits(gate)).sum())
print(f'{tot} outputs, {bad} differ; conv-input copies differing: {badc}; gate copies differing: {badg}')
