#!/usr/bin/env python3
"""Popcount sign screen vs the float sign screen on real MTP hidden states, and expected acceptance of both on the
recorded (hidden, target distribution) pairs.  usage: test_pop_screen.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
from fastnano import draft as FD, topk as TK
H = np.load(OPT + '/val/mtp_hidden.npy'); P = np.load(OPT + '/val/pairs.npz'); LOGMINP = float(np.log(0.005))
def run(pop, h):
    FD.state['pop'] = pop
    bm, x = FD.screen(head, h); sel = TK.select_blocks(bm)[0]; lg = FD.draft_logits(head, h); mx.eval(bm, sel, lg)
    return np.array(bm).reshape(-1), set(np.array(sel).reshape(-1).tolist()), np.array(lg)
common = []; dmax = []; same_top = 0; tv = []
for i in range(0, 1006, 3):
    for dt in (mx.bfloat16,) if i % 2 else (mx.float32,):
        h = mx.array(H[i]).astype(dt)
        b0, s0, l0 = run(False, h); b1, s1, l1 = run(True, h)
        common.append(len(s0 & s1)); dmax.append(np.abs(b0 - b1).max()); same_top += int(l0.argmax() == l1.argmax())
        def dist(l):
            m = l.max(); keep = l >= m + LOGMINP; q = np.where(keep, np.exp(l.astype(np.float64) - m), 0.0); return q / q.sum()
        tv.append(0.5 * np.abs(dist(l0) - dist(l1)).sum())
n = len(common)
print(f'{n} states: selected blocks in common mean {np.mean(common):.2f} / 64, min {min(common)}; block-max score |diff| mean {np.mean(dmax):.3f}, max {max(dmax):.3f}; same top token {same_top}/{n}; total variation between the two draft distributions mean {np.mean(tv):.5f}, max {max(tv):.4f}, above 0.01 in {sum(t > 0.01 for t in tv)}')
# expected acceptance on the recorded pairs with each screen
p_ids = P['p_ids']; p = np.exp(P['p_lp'].astype(np.float64)); case = P['case']; acc = {False: [], True: []}
for i in range(len(case)):
    h = mx.array(P['h'][i])
    for pop in (False, True):
        FD.state['pop'] = pop; l = np.array(FD.draft_logits(head, h)); m = l.max(); z = np.exp(l[l >= m + LOGMINP].astype(np.float64) - m).sum()
        acc[pop].append(sum(min(pv, np.exp(float(l[t]) - m) / z) for t, pv in zip(p_ids[i].tolist(), p[i].tolist()) if pv > 0 and l[t] >= m + LOGMINP))
for pop in (False, True):
    a = np.array(acc[pop]); print(f'expected acceptance on {len(a)} pairs, {"popcount" if pop else "float   "} screen: ' + '  '.join(f'{nm} {a[case == c].mean()*100:.2f}%' for c, nm in enumerate(('story', 'code', 'explain'))) + f'  all {a.mean()*100:.3f}%')
