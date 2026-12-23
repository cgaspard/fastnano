#!/usr/bin/env python3
"""List the primitives of the non-backbone part of a cycle in the real fastnano loop: the draft chain and the verify
step, each exported once with its inputs evaluated (so the backbone pass is a leaf).  usage: cycle_ops.py MODEL"""
import os, sys, re, tempfile, numpy as np, mlx.core as mx
import loop_bench as LB
from loop_bench import bg
from mlx.utils import tree_flatten
model, proc, adapter, cap = LB.setup(sys.argv[1]); lm = model.language_model
from fastnano import overlay, minp, runtime as RT
overlay.install(lm, verbose=False); minp.install(verify=True, draft=True); RT.install(lm)
VIEW = {'Reshape', 'Slice', 'Squeeze', 'ExpandDims', 'Transpose', 'Flatten', 'Unflatten', 'Split', 'Broadcast', 'StopGradient', 'Depends'}
AT = int(os.environ.get('AT', '30')); N = {'chain': 0, 'verify': 0}
def dump(tag, arrays):
    f = tempfile.mktemp(suffix='.dot'); mx.export_to_dot(f, *arrays); txt = open(f).read(); os.remove(f)
    labels = re.findall(r'label ="([A-Za-z0-9_ ]+)"', txt); prims = [l for l in labels if not l.isdigit()]
    real = [p for p in prims if p not in VIEW]
    print(f'--- {tag}: {len(prims)} primitives, {len(real)} that may dispatch')
    print('   ' + ' > '.join(real), flush=True)
def leaves(x):
    out = []
    def walk(v):
        if isinstance(v, mx.array): out.append(v)
        elif isinstance(v, (list, tuple)): [walk(i) for i in v]
        elif isinstance(v, dict): [walk(i) for i in v.values()]
        elif hasattr(v, 'state'):
            try: walk(v.state)
            except Exception: pass
        elif hasattr(v, '__dict__'): [walk(i) for i in vars(v).values() if isinstance(i, (mx.array, list, tuple, dict))]
    walk(x); return out
orig_chain = bg._chain_next_drafts
def chain(gen_batch, state, hidden_rows, committed, prev_buf, depth=None, **kw):
    N['chain'] += 1
    if N['chain'] != AT: return orig_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    mx.eval(hidden_rows, committed, *leaves(state.mtp_cache))
    out = orig_chain(gen_batch, state, hidden_rows, committed, prev_buf, depth, **kw)
    acc = state.draft_accept_lps
    extra = [getattr(acc, n) for n in ('ids', 'logq') if isinstance(getattr(acc, n, None), mx.array)] if not isinstance(acc, list) else list(acc)
    print('   draft_accept_lps is', type(acc).__name__, [(n, getattr(acc, n).shape) for n in ('ids', 'logq') if isinstance(getattr(acc, n, None), mx.array)])
    dump(f'draft chain (depth {depth}, {int(committed.shape[0])} committed)', [state.drafts] + extra)
    return out
bg._chain_next_drafts = chain
orig_verify = bg._verify_stochastic
def verify(sampler, combined_lp, drafts, draft_accept_lps):
    N['verify'] += 1
    if N['verify'] != AT: return orig_verify(sampler, combined_lp, drafts, draft_accept_lps)
    acc = draft_accept_lps
    mx.eval(combined_lp, drafts, *([getattr(acc, n) for n in ('ids', 'logq') if isinstance(getattr(acc, n, None), mx.array)] if not isinstance(acc, list) else acc))
    out = orig_verify(sampler, combined_lp, drafts, draft_accept_lps)
    dump(f'verify ({int(drafts.shape[0])} drafts, lp {combined_lp.shape} {combined_lp.dtype})', [out])
    return out
bg._verify_stochastic = verify
# the head path: final hidden -> combined_lp
from fastnano import head as FH
ids = LB.encode(proc, LB.PROMPTS['story'])
for depth in (1, 2):
    lm._omlx_mtp_depth = depth; lm._omlx_mtp_depth_fixed = True; os.environ['FASTNANO_FIXDEPTH'] = str(depth); RT.FIXDEPTH = depth
    N.update(chain=0, verify=0)
    toks, ttft, rate = LB.generate(adapter, ids, 120, 5)
    print(f'depth {depth}: {rate:.1f} tok/s; chain calls {N["chain"]}, verify calls {N["verify"]}; fast top-k calls {minp.stats["fast_topk"]}')
