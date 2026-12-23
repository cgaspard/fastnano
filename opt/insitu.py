#!/usr/bin/env python3
"""In-situ cost of every operation of the armed 2-row verify pass.

One pass is run eagerly and every wrapped call's output is recorded. Then, for one operation at a time, the call is
replaced by its recorded output (kept dependent on the call's inputs with mx.depends, so nothing upstream is pruned) and
the pipelined pass is timed again: the difference is what that operation costs inside the real pass.
    python insitu.py MODEL [ROWS] [name ...]"""
import os, sys, time, collections, numpy as np, mlx.core as mx, mlx.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import language as L, moe as M, gdp as G
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay, kernels as K, gdpconv as GC, router as R
overlay.install(lm, verbose=False)
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ONLY = sys.argv[3:]

MODE = {'m': 'run', 'target': None, 'active': False}
STORE = {}; CUR = {'li': -1}; SEQ = collections.Counter(); CALLS = collections.Counter(); BYTES = collections.Counter()

def _arrays(args, kwargs):
    out = []
    for a in list(args) + list(kwargs.values()):
        if isinstance(a, mx.array): out.append(a)
        elif isinstance(a, (list, tuple)): out += [b for b in a if isinstance(b, mx.array)]
    return out

def wrap(name, f, nbytes=None):
    def g(*args, **kwargs):
        nm = name(args) if callable(name) else name
        if nm is None:
            return f(*args, **kwargs)
        li = -2 if nm == 'res.final' else CUR['li']
        if nm == 'res.final': SEQ[(nm, li)] = 0
        key = (nm, li, SEQ[(nm, li)]); SEQ[(nm, li)] += 1
        if MODE['m'] == 'const' and MODE['active'] and MODE['target'] == nm:
            rec = STORE[key]; deps = _arrays(args[1:] if hasattr(args[0], 'parameters') else args, kwargs)
            if isinstance(rec, (tuple, list)):
                return type(rec)(mx.depends(list(rec), deps))
            return mx.depends([rec], deps)[0]
        out = f(*args, **kwargs)
        if MODE['m'] == 'record' and MODE['active']:
            mx.eval(out); STORE[key] = out; CALLS[nm] += 1
            if nbytes is not None: BYTES[nm] += nbytes(args)
        return out
    return g

# --- module instances -> names
REG = {}
for li, layer in enumerate(lm.model.layers):
    sa = layer.self_attn
    if layer.is_linear_attention:
        REG[id(sa.wqkv_gate)] = 'gdp.wqkv'; REG[id(sa.o_proj)] = 'gdp.o_proj'; REG[id(sa.w_decay_beta)] = 'gdp.w_decay'; REG[id(sa.o_norm)] = 'gdp.o_norm'
    else:
        REG[id(sa.qkv_proj)] = 'att.qkv'; REG[id(sa.o_proj)] = 'att.o_proj'
    m = layer.mlp
    if isinstance(m, M.MistralLatentMoE):
        REG[id(m.gate)] = 'moe.gate'; REG[id(m.routed_expert_down_proj)] = 'moe.down'; REG[id(m.routed_expert_up_proj)] = 'moe.up'
        REG[id(m.routed_expert_norm)] = 'moe.rnorm'; REG[id(m.shared_experts.w1)] = 'moe.sh_w1'; REG[id(m.shared_experts.w2)] = 'moe.sh_w2'
    elif m is not None:
        REG[id(m.w1)] = 'ffn.w1'; REG[id(m.w2)] = 'ffn.w2'
def pbytes(args):
    from mlx.utils import tree_flatten
    return sum(v.nbytes for _, v in tree_flatten(args[0].parameters()))
by_id = lambda args: REG.get(id(args[0]))
for cls in (nn.QuantizedLinear, nn.Linear, nn.RMSNorm, G.RMSNormGated):
    cls.__call__ = wrap(by_id, cls.__call__, pbytes)

# --- functions
L.wide_read2_rms_norm = wrap('res.read2', L.wide_read2_rms_norm)
M.WideResidualReadout.read_normed = wrap(lambda a: 'res.final' if a[0] is lm.model.wide_residual_readout else 'res.read', M.WideResidualReadout.read_normed)
M.WideResidualConnection.write = wrap('res.write', M.WideResidualConnection.write)
GC.conv_silu = wrap('gdp.conv', GC.conv_silu)
G._gdp_gates = wrap('gdp.gates', G._gdp_gates)
G.gdp_recurrence = wrap('gdp.recur', G.gdp_recurrence)
R.route = wrap('moe.router', R.route)
K.relu2_mask = wrap('moe.w1', K.relu2_mask, lambda a: a[3].size * (4096 * 96 * 4 + 4096 * 24))
M.clamped_relu2 = wrap(lambda a: 'moe.sh_act' if a[0].shape[-1] == 4096 else 'ffn.act', M.clamped_relu2)
def _w2s(h, mask, wt, st, indices, scores, nb):
    b, t = indices.shape[:2]; m = b * t; g = 128 // nb
    k = K._kernel2(f"fn_mxfp4_w2t_sparse_v2_nb{nb}", ("h", "mask", "wt", "st", "indices", "scores"), ("partial",), K._W2T_SPARSE_V2 % {"NB": nb})
    return k(inputs=[h, mask, wt, st, indices, scores], grid=(32 * g, m * 10, 1), threadgroup=(32, 1, 1),
             output_shapes=[(m * 10 * g, 768)], output_dtypes=[mx.float32])[0]
W2S = wrap('moe.w2_sparse', _w2s)
RED = wrap('moe.reduce', K.reduce_stream)
def w2t_split(h, mask, wt, st, indices, scores, nb=4):
    b, t = indices.shape[:2]
    return RED(W2S(h, mask, wt, st, indices, scores, nb), b * t, 10 * (128 // nb), (b, t, 768))
K.w2t_sparse_v3 = w2t_split
for name in ('MistralSparseMQAAttention',):
    cls = getattr(__import__('omlx.patches.mistral_large5.sparse_mqa', fromlist=[name]), name, None)

orig_forward = L.MistralLarge5DecoderLayer._forward
def forward(self, *a, **k):
    CUR['li'] = self.layer_idx
    for key in [key for key in SEQ if key[1] == self.layer_idx]: SEQ[key] = 0
    return orig_forward(self, *a, **k)
L.MistralLarge5DecoderLayer._forward = forward
orig_verify = L.MistralLarge5DecoderLayer._verify_gdp
def verify(self, streams, cache, sink):
    if MODE['m'] == 'record' and MODE['active']:
        y, _ = self._forward(streams, None, cache, None, sink); return y
    return orig_verify(self, streams, cache, sink)
L.MistralLarge5DecoderLayer._verify_gdp = verify

ids = np.load(HERE + '/val/gen_story.npy').tolist()
def bench(n=40, record=False):
    cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits)
    pos = 256
    def one():
        nonlocal pos
        toks = mx.array([ids[pos:pos + ROWS]]); pos += ROWS
        MODE['active'] = True
        try:
            return bg._call_backbone_captured(lm, toks, cache, n_confirmed=1)
        finally:
            MODE['active'] = False
    if record:
        MODE['m'] = 'record'; r = one(); mx.eval(r[0], r[1]); MODE['m'] = 'run'; return
    for _ in range(6):
        r = one(); mx.eval(r[0], r[1])
    t0 = time.perf_counter(); outs = []
    for _ in range(n):
        r = one(); mx.async_eval(r[0], r[1]); outs.append(r[0])
    mx.eval(outs[-1])
    return (time.perf_counter() - t0) / n * 1e3

bench(record=True)
names = sorted(CALLS) if not ONLY else ONLY
print(f'{ROWS}-row armed verify pass; recorded {sum(CALLS.values())} calls of {len(CALLS)} operations', flush=True)
res = collections.defaultdict(list)
ROUNDS = int(os.environ.get('ROUNDS', '3'))
for rnd in range(ROUNDS):
    for nm in [None] + names:
        MODE['m'] = 'run' if nm is None else 'const'; MODE['target'] = nm
        overlay.set_enabled(lm)
        res[nm].append(bench())
    MODE['m'] = 'run'
base = min(res[None])
print(f'baseline pass {base:.3f} ms  ({" ".join(f"{x:.2f}" for x in res[None])})')
rows = []
for nm in names:
    d = base - min(res[nm]); n = CALLS[nm]; mb = BYTES[nm] / 1e6
    floor = mb / 520e3 * 1e3            # ms at 520 GB/s
    rows.append((d, nm, n, mb, floor))
tot = 0.0
print(f'{"operation":16s} {"calls":>5s} {"ms/pass":>8s} {"us/call":>8s} {"MB read":>8s} {"floor ms":>8s} {"excess ms":>9s} {"excess us/call":>14s}')
for d, nm, n, mb, floor in sorted(rows, reverse=True):
    tot += d
    print(f'{nm:16s} {n:5d} {d:8.3f} {d / n * 1e3:8.1f} {mb:8.1f} {floor:8.3f} {d - floor:9.3f} {(d - floor) / n * 1e3:14.1f}')
print(f'sum of listed operations {tot:.2f} ms of {base:.2f}')
