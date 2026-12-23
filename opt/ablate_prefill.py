#!/usr/bin/env python3
"""GPU time of each component of a verify pass, by removing it (outputs are wrong; only the timing matters)."""
import os, sys, time, contextlib, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import moe as MOE, gdp as GDP, sparse_mqa as SM, language as L
from omlx.patches.mlx_lm_mtp import batch_generator as bg
import mlx.nn as nn
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
if os.environ.get('OVERLAY', '1') == '1':
    from fastnano import overlay; overlay.install(lm, verbose=False)
import loop_bench as LB
tr = open(os.path.expanduser('~/models/mistral-5-nano/tests/incident.txt')).read()
long_prompt = "\n\n".join(f"--- DAY {d} ---\n" + tr.replace("Lakeview", f"Lakeview (day {d})") for d in range(1, 5))
ids = LB.encode(proc, long_prompt)
CHUNK = int(os.environ.get('CHUNK', '2048')); NCHUNK = int(os.environ.get('NCHUNK', '3')); ROWS = CHUNK
print(f'{len(ids)} prompt tokens; timing {NCHUNK} chunks of {CHUNK}')

def reset():
    for l in lm.model.layers:
        for k in [k for k in l.__dict__ if k.startswith('_gdp_block_')]:
            object.__delattr__(l, k)

def flat(xs):
    r = []
    for x in xs:
        if isinstance(x, (list, tuple)): r.extend(flat(x))
        elif x is not None: r.append(x)
    return r

def bench(n=None):
    """ms per chunk of prompt processing (fresh cache, logits skipped as the server does)."""
    best = 1e9
    for rep in range(2):
        cache = lm.make_cache(); x = mx.array([ids[:CHUNK * NCHUNK]]); mx.eval(x)
        t0 = time.perf_counter()
        for i in range(0, CHUNK * NCHUNK, CHUNK):
            out = lm(x[:, i:i + CHUNK], cache=cache, skip_logits=True)
            mx.eval(out.logits, flat([c.state for c in cache]))
        best = min(best, (time.perf_counter() - t0) / NCHUNK * 1e3)
        del cache; mx.clear_cache()
    return best

@contextlib.contextmanager
def patched(obj, name, fn):
    old = getattr(obj, name); setattr(obj, name, fn)
    try: yield
    finally: setattr(obj, name, old)

Z = lambda x, n=None: mx.zeros((*x.shape[:-1], n or x.shape[-1]), dtype=x.dtype)
linear_ids = {}
def const_linear(pred):
    """Replace the output of matching (Quantized)Linear calls by zeros of the right shape."""
    oq, ol = nn.QuantizedLinear.__call__, nn.Linear.__call__
    def callq(self, x):
        if pred(self): return Z(x, self.weight.shape[0])
        return oq(self, x)
    def calll(self, x):
        if pred(self): return Z(x, self.weight.shape[0])
        return ol(self, x)
    @contextlib.contextmanager
    def both():
        with patched(nn.QuantizedLinear, '__call__', callq), patched(nn.Linear, '__call__', calll):
            yield
    return both()

gdp_mods = [l.self_attn for l in lm.model.layers if l.is_linear_attention]
att_mods = [l.self_attn for l in lm.model.layers if not l.is_linear_attention]
moe_mods = [l.mlp for l in lm.model.layers if isinstance(l.mlp, MOE.MistralLatentMoE)]
ffn_mods = [l.mlp for l in lm.model.layers if l.mlp is not None and not isinstance(l.mlp, MOE.MistralLatentMoE)]
print(f'{len(gdp_mods)} GDP, {len(att_mods)} attention, {len(moe_mods)} MoE, {len(ffn_mods)} dense FFN layers')
ids_of = lambda mods, attr: {id(getattr(m, attr)) for m in mods}
wqkv, wdb, oproj = ids_of(gdp_mods, 'wqkv_gate'), ids_of(gdp_mods, 'w_decay_beta'), ids_of(gdp_mods, 'o_proj')
gate, down, up = ids_of(moe_mods, 'gate'), ids_of(moe_mods, 'routed_expert_down_proj'), ids_of(moe_mods, 'routed_expert_up_proj')
sh1 = {id(m.shared_experts.w1) for m in moe_mods}; sh2 = {id(m.shared_experts.w2) for m in moe_mods}
def sizes(idset):
    tot = 0
    for l in lm.model.layers:
        for _, m in l.named_modules():
            if id(m) in idset: tot += m.weight.nbytes + (m.scales.nbytes if 'scales' in m else 0) + (m.biases.nbytes if 'biases' in m else 0)
    return tot / 1e6

def v_switch():
    orig = MOE.SwitchClampedReLU2MLP.__call__
    return patched(MOE.SwitchClampedReLU2MLP, '__call__', lambda self, x, indices, scores=None, weighted_sum=False: Z(x))
def v_moe():
    return patched(MOE.MistralLatentMoE, '__call__', lambda self, a, b: Z(a))
def v_shared():
    return patched(MOE.ClampedReLU2FeedForward, '__call__', lambda self, x: Z(x))
def v_conv():
    def call(self, x):       # depthwise conv over a (1, 3+rows, C) window -> (1, rows, C)
        return x[:, 3:, :]
    return patched(nn.Conv1d, '__call__', call)
def v_rec():
    def rec(q, k, v, g, beta, state=None, mask=None, return_all_states=False):
        b, s, h, dk = q.shape; dv = v.shape[-1]
        y = mx.zeros((b, s, h, dv), dtype=q.dtype)
        if state is None: state = mx.zeros((b, h, dv, dk), dtype=mx.float32)
        st = mx.broadcast_to(state[:, None], (b, s, h, dv, dk)) if return_all_states else state
        return y, st
    return patched(GDP, 'gdp_recurrence', rec)
def v_onorm():
    return patched(GDP.RMSNormGated, '__call__', lambda self, x, gate: x)
def v_gates():
    def gates(decay, beta_logits, a_log, dt_bias, lower_bound):
        return decay.astype(mx.float32), beta_logits.astype(mx.float32)
    return patched(GDP, '_gdp_gates', gates)
def v_att():
    def call(self, x, mask=None, cache=None, shared_topk_idx=None):
        return Z(x), None
    return patched(SM.MistralSparseMQAAttention, '__call__', call)
def v_read():
    import omlx.patches.mistral_large5.kernels as K
    return None

variants = [
    ('full pass', None, 0),
    ('GDP wqkv_gate matmul', lambda: const_linear(lambda m: id(m) in wqkv), sizes(wqkv)),
    ('GDP decay/beta matmul', lambda: const_linear(lambda m: id(m) in wdb), sizes(wdb)),
    ('GDP conv1d', v_conv, 0),
    ('GDP gates', v_gates, 0),
    ('GDP recurrence', v_rec, 0),
    ('GDP output norm', v_onorm, 0),
    ('GDP o_proj matmul', lambda: const_linear(lambda m: id(m) in oproj), sizes(oproj)),
    ('attention layers (8)', v_att, 0),
    ('MoE router matmul', lambda: const_linear(lambda m: id(m) in gate), sizes(gate)),
    ('MoE down-proj matmul', lambda: const_linear(lambda m: id(m) in down), sizes(down)),
    ('MoE routed experts', v_switch, 0),
    ('MoE up-proj matmul', lambda: const_linear(lambda m: id(m) in up), sizes(up)),
    ('MoE shared w1 matmul', lambda: const_linear(lambda m: id(m) in sh1), sizes(sh1)),
    ('MoE shared w2 matmul', lambda: const_linear(lambda m: id(m) in sh2), sizes(sh2)),
    ('MoE shared expert (all)', v_shared, sizes(sh1) + sizes(sh2)),
    ('MoE whole', v_moe, 0),
]
only = os.environ.get('ONLY')
res = {}
for rnd in range(int(os.environ.get('ROUNDS', '2'))):
    for name, mk, mb in variants:
        if only and name != 'full pass' and only not in name: continue
        reset()
        if mk is None: t = bench()
        else:
            with mk(): reset(); t = bench()
        res.setdefault(name, []).append(t)
reset()
full = min(res['full pass'])
print(f'{"component":28s} {"chunk ms":>8s} {"cost ms":>8s} {"share":>6s}   tok/s without it')
for name, mk, mb in variants:
    if name not in res: continue
    t = min(res[name])
    print(f'{name:28s} {t:8.1f} {full - t:8.1f} {100 * (full - t) / full:5.1f}%   {CHUNK / t * 1e3:7.0f}   {" ".join(f"{x:.1f}" for x in res[name])}')
print(f'full: {CHUNK / full * 1e3:.0f} tok/s')
