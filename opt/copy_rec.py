#!/usr/bin/env python3
"""Record generation runs cycle by cycle for the copy-draft policy analysis (copy_policy.py).
Per cycle: generated tokens committed before it, drafts k, accepted m, copy cycle or MTP cycle, duration (entry to the
next entry).   usage: WIDE=16 ENTER=12 SEEDS=2 copy_rec.py MODEL out.npz case [case...]"""
import os, sys, time, numpy as np, mlx.core as mx
import loop_bench as LB
from copy_cases import CASES
from omlx.patches.mlx_lm_mtp import batch_generator as bg, context_copy as CC
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
lm._omlx_mtp_depth = 3; lm._omlx_mtp_depth_fixed = False
WIDE = int(os.environ.get('WIDE', '16'))
if WIDE: lm._omlx_mtp_max_verify_rows = WIDE
CC._ENTER_MATCH = int(os.environ.get('ENTER', '12'))
WM = int(os.environ.get('WIDEMATCH', '0'))
if WM:
    _init = CC.ContextCopy.__init__
    def init(self, *a, **k):
        _init(self, *a, **k); self._wide_match = WM
    CC.ContextCopy.__init__ = init
try:
    from fastnano import copydraft
    copydraft.install() if os.environ.get('POLICY', '0') == '1' else None
except ImportError:
    pass
rec = []; cur = {'base': 0, 't': 0.0}
orig = bg._settled_verify
def settled(host, smp, combined, drafts, q):
    ts = time.perf_counter(); out = orig(host, smp, combined, drafts, q)
    rec.append([cur['base'], int(drafts.shape[0]), int(out[0]), int(type(q) is bg.SparseDraftQ and int(q.ids.shape[-1]) == 1), cur['t'], ts, 0.0])
    return out
bg._settled_verify = settled
_cyc = bg._run_verify_cycle_chain
def cycle(gen_batch, state, **kw):
    cur['base'] = int(gen_batch._num_tokens[0]) + len(state.queue); cur['t'] = time.perf_counter(); n0 = len(rec)
    try:
        return _cyc(gen_batch, state, **kw)
    finally:
        if len(rec) > n0: rec[-1][6] = time.perf_counter()
bg._run_verify_cycle_chain = cycle
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0)
data = {}; SEEDS = int(os.environ.get('SEEDS', '1')); tot_tok = tot_t = 0.0
for name in sys.argv[3:]:
    text, n = CASES[name]; n = int(os.environ.get('N', n)); ids = LB.encode(proc, text)
    for seed in range(1234, 1234 + SEEDS):
        rec.clear(); stamps = []
        toks, ttft, rate = LB.generate(adapter, ids, n, seed, on_token=lambda r: stamps.append(time.perf_counter()))
        c = np.array(rec, dtype=np.float64); key = f'{name}@{seed}'
        data[key + '_prompt'] = np.array(ids, dtype=np.int64); data[key + '_out'] = np.array(toks, dtype=np.int64); data[key + '_cyc'] = c
        data[key + '_rate'] = np.array([rate]); tot_tok += len(toks) - 1; tot_t += (len(toks) - 1) / rate
        cp = c[c[:, 3] == 1]
        if os.environ.get('PHASES') == '1' and len(c) > 3:
            d = c[1:, 4] - c[:-1, 4]; wait = c[:-1, 5] - c[:-1, 4]; post = c[:-1, 6] - c[:-1, 5]; emit = c[1:, 4] - c[:-1, 6]
            prevk = np.concatenate([[0], c[:-2, 1]]); prevcopy = np.concatenate([[0], c[:-2, 3]])
            for label, sel in (('MTP k=1', (c[:-1, 3] == 0) & (c[:-1, 1] == 1)), ('MTP k=2', (c[:-1, 3] == 0) & (c[:-1, 1] == 2)), ('MTP k=3', (c[:-1, 3] == 0) & (c[:-1, 1] == 3)),
                               ('copy k=7', (c[:-1, 3] == 1) & (c[:-1, 1] == 7)), ('copy k=15', (c[:-1, 3] == 1) & (c[:-1, 1] == 15)),
                               ('copy k=15 after copy k=15', (c[:-1, 3] == 1) & (c[:-1, 1] == 15) & (prevcopy == 1) & (prevk == 15))):
                if sel.sum() >= 3: print(f'    {label:26s} n={int(sel.sum()):4d}  cycle {1e3 * np.median(d[sel]):6.2f} ms = wait for the pass {1e3 * np.median(wait[sel]):6.2f} + host after sync {1e3 * np.median(post[sel]):5.2f} + emit {1e3 * np.median(emit[sel]):5.2f}')
        print(f'{key:18s} {len(toks):5d} tok at {rate:6.1f} tok/s, {len(c)} cycles ({len(toks) / len(c):.2f} tok/cycle); copy cycles {len(cp)}: drafted {int(cp[:, 1].sum())} accepted {int(cp[:, 2].sum())}', flush=True)
print(f'TOTAL {tot_tok / tot_t:.1f} tok/s over {int(tot_tok)} tokens')
np.savez_compressed(sys.argv[2], **data)
