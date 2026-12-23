#!/usr/bin/env python3
"""Interleaved in-process A/B of runtime switches: one model load, the configurations alternate generation by generation
(same prompts and seeds), so machine-state drift hits all of them alike.
usage: DEPTH=2 CONFIGS='base:;nodeep:deep=0' rt_ab.py MODEL [cases...]     switches: deep unified rowfold compact pop spec"""
import os, re, sys, time, logging, numpy as np, mlx.core as mx
import loop_bench as LB
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT, draft as FD, mtpfold as MF
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
logging.getLogger('fastnano').addHandler(cap); logging.getLogger('fastnano').setLevel(logging.INFO)
def setdepth(d):
    if d == 'a':
        lm._omlx_mtp_depth = 3; lm._omlx_mtp_depth_fixed = False; RT.FIXDEPTH = 0
    else:
        lm._omlx_mtp_depth = int(d); lm._omlx_mtp_depth_fixed = True; RT.FIXDEPTH = int(d)
D = os.environ.get('DEPTH', '2')
COST0, DEEPER0, ALPHA0, RHO0 = RT._Depth.COST, RT._Depth.DEEPER, RT._Depth.ALPHA, RT._Depth.RHO
DEFAULT = {'deep': True, 'unified': True, 'rowfold': True, 'compact': True, 'pop': True, 'spec': True}
import ctypes
_libc = ctypes.CDLL(None)
QOS = {'ui': 0x21, 'init': 0x19, 'default': 0x15, 'utility': 0x11}
from omlx.patches.mlx_lm_mtp import context_copy as CC
WIDE0 = int(os.environ.get('WIDE', '0')); COPYCFG = {'widematch': 0}
_cc_init = CC.ContextCopy.__init__
def _cc_init2(self, *a, **k):
    _cc_init(self, *a, **k)
    if COPYCFG['widematch']: self._wide_match = COPYCFG['widematch']
CC.ContextCopy.__init__ = _cc_init2
TEMP = os.environ.get('TEMP')
def apply(c):
    v = dict(DEFAULT); v.update(c)
    import gc
    FH.MAX_ROWS = int(v.get('headrows', 4))
    # context-copy drafting policy (oMLX module constants; the ContextCopy object is rebuilt for every request)
    wide = int(v.get('wide', WIDE0))
    if wide: lm._omlx_mtp_max_verify_rows = wide
    elif '_omlx_mtp_max_verify_rows' in lm.__dict__: del lm.__dict__['_omlx_mtp_max_verify_rows']
    CC._ENTER_MATCH = int(v.get('enter', 12)); CC._NARROW_COPY = int(v.get('narrow', 7))
    CC._MISSES_BEFORE_QUIET = int(v.get('misses', 4)); CC._QUIET_CYCLES = int(v.get('quiet', 8))
    COPYCFG['widematch'] = int(v.get('widematch', 0))
    mode = v.get('gcmode', 'on')
    gc.unfreeze(); gc.set_threshold(700, 10, 10); gc.enable()
    if mode == 'off': gc.disable()
    elif mode == 'freeze': gc.collect(); gc.freeze()
    elif mode == 'thr': gc.set_threshold(20000, 20, 20)
    elif mode == 'both': gc.collect(); gc.freeze(); gc.set_threshold(20000, 20, 20)
    if 'qos' in v:
        rc = _libc.pthread_set_qos_class_self_np(QOS[v['qos']], 0)
        if rc: print('qos rc', rc)
    setdepth(v.get('depth', D))
    RT._Depth.COST = (1.0, 1.0) + tuple(float(x) for x in v['cost'].split('/')) + (9.0, 9.0) if 'cost' in v else COST0
    RT._Depth.DEEPER = float(v.get('deeper', DEEPER0)); RT._Depth.ALPHA = float(v.get('alpha', ALPHA0)); RT._Depth.RHO = float(v.get('rho', RHO0))
    RT.opts['deep'] = v['deep']; RT.opts['unified'] = v['unified']; RT.opts['spec'] = v['spec']; RT.opts['copyspec'] = bool(v.get('copyspec', True))
    RT.opts['rowfold'] = MF.state['enabled'] = v['rowfold']
    RT.opts['compact'] = FD.state['compact'] = v['compact']
    FD.state['pop'] = v['pop']
configs = []
for item in os.environ.get('CONFIGS', 'base:;nodeep:deep=0').split(';'):
    name, _, body = item.partition(':')
    configs.append((name, {kv.split('=')[0]: (kv.split('=')[1] if kv.split('=')[0] in ('depth', 'cost', 'deeper', 'alpha', 'rho', 'qos', 'gcmode', 'hscreen', 'headrows', 'wide', 'enter', 'narrow', 'misses', 'quiet', 'widematch') else kv.split('=')[1] != '0') for kv in body.split(',') if kv}))
cases = sys.argv[2:] or ['story', 'code', 'explain']
from copy_cases import CASES as _CC
for _k, (_text, _n) in _CC.items(): LB.PROMPTS.setdefault(_k, _text)
from fastnano import head as FH
N = int(os.environ.get('N', 400)); ROUNDS = int(os.environ.get('ROUNDS', 3)); SEEDS = int(os.environ.get('SEEDS', 2))
from omlx.utils.sampling import make_sampler
GREEDY = make_sampler(temp=0.0, top_p=1.0, min_p=0.0, top_k=0) if os.environ.get('GREEDY') == '1' else None
setdepth(D)
LB.generate(adapter, LB.encode(proc, 'Say hi.'), 24, 0)
res = {}; SHA = {}
for rnd in range(ROUNDS):
    for case in cases:
        ids = LB.encode(proc, LB.PROMPTS[case])
        for seed in range(1234, 1234 + SEEDS):
            order = configs if (rnd + seed) % 2 == 0 else configs[::-1]
            for name, c in order:
                apply(c); cap.lines.clear()
                toks, ttft, rate = LB.generate(adapter, ids, N or _CC[case][1], seed, sampler=GREEDY)
                line = next((l for l in cap.lines if 'cycles=' in l and 'tok/cycle' in l), '')
                m = re.search(r'tokens=(\d+) cycles=(\d+).*accept=(\d+)/(\d+)', line)
                cyc = int(m.group(2)); acc, dr = int(m.group(3)), int(m.group(4))
                res.setdefault((name, case), []).append((1000.0 * (len(toks) - 1) / rate / cyc, rate, len(toks) / cyc, acc, dr, len(ids) / ttft))
                import hashlib; SHA.setdefault((case, seed), {})[name] = hashlib.sha1(np.array(toks, dtype=np.int64).tobytes()).hexdigest()[:8]
print(f'depth {D}, N={N or "per case"}, {ROUNDS} rounds x {SEEDS} seeds, interleaved' + (', greedy' if GREEDY else ''))
for case in cases:
    for name, _ in configs:
        r = np.array(res[(name, case)])
        print(f'  {case:8s} {name:10s} ms/cycle median {np.median(r[:,0]):6.2f} (min {r[:,0].min():6.2f})  tok/s mean {r[:,1].mean():6.1f} median {np.median(r[:,1]):6.1f}  tok/cycle {r[:,2].mean():.3f}  accepted {100*r[:,3].sum()/r[:,4].sum():.1f}%  prefill {r[:,5].min():.0f}-{r[:,5].max():.0f}')
for name, _ in configs:
    r = np.concatenate([np.array(res[(name, c)]) for c in cases])
    print(f'  ALL      {name:10s} ms/cycle median {np.median(r[:,0]):6.2f} mean {r[:,0].mean():6.2f}  tok/s mean {r[:,1].mean():6.1f}  tok/cycle {r[:,2].mean():.3f}  accepted {100*r[:,3].sum()/r[:,4].sum():.2f}% of {int(r[:,4].sum())}')

same = sum(1 for v in SHA.values() if len(set(v.values())) == 1)
print(f'identical token sequences across configurations: {same} of {len(SHA)} (case, seed) pairs')
