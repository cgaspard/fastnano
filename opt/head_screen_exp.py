#!/usr/bin/env python3
"""Offline feasibility of a certified exact output-head screen: 4-bit proxy + rigorous per-(row,group) residual bound, exact rescoring of survivors."""
import sys, time, numpy as np, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5.kernels import affine_q4_decode_head
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
head = lm.lm_head; V = head.weight.shape[0]
wq4, s4, b4 = lm._get_mtp_draft_lm_head()
print('head', head.weight.shape, head.scales.dtype, 'q4', wq4.shape, s4.dtype)
# residual norms per (row, group of 64) and per row
t = time.perf_counter(); rho_g = []; 
for a in range(0, V, 16384):
    W = mx.dequantize(head.weight[a:a+16384], head.scales[a:a+16384], head.biases[a:a+16384], group_size=64, bits=8, mode='affine').astype(mx.float32)
    W4 = mx.dequantize(wq4[a:a+16384], s4[a:a+16384], b4[a:a+16384], group_size=64, bits=4, mode='affine').astype(mx.float32)
    R = (W - W4).reshape(-1, 48, 64)
    r = mx.sqrt(mx.sum(R * R, axis=-1)); mx.eval(r); rho_g.append(np.array(r))
rho_g = np.concatenate(rho_g); rho = np.sqrt((rho_g ** 2).sum(-1))
print(f'residual norms in {time.perf_counter()-t:.1f}s; rho_g mean {rho_g.mean():.4f}; per-row rho mean {rho.mean():.4f}')
ids = np.load('val/gen_story.npy').tolist()[:260] + np.load('val/gen_code.npy').tolist()[:260] + np.load('val/gen_explain.npy').tolist()[:260]
cache = lm.make_cache(); hs = []
for i in range(0, len(ids), 260):
    cache = lm.make_cache(); out = lm(mx.array([ids[i:i+260]]), cache=cache, return_hidden=True); h = out.hidden_states.astype(mx.float32); mx.eval(h); hs.append(np.array(h[0, 32:]))
H = np.concatenate(hs); print('positions', H.shape)
M = 5.2983   # -ln(0.005)
stats = []
for n in range(0, H.shape[0], 8):
    hb = mx.array(H[n:n+8])[None]
    Z = np.array(lm._project_logits(hb)[0].astype(mx.float32)); Zp = np.array(affine_q4_decode_head(hb, wq4, s4, b4)[0])
    for k in range(Z.shape[0]):
        h = H[n + k]; eta = np.sqrt((h.reshape(48, 64) ** 2).sum(-1))
        eps = rho_g @ eta; eps_row = rho * np.linalg.norm(h)
        z, zp = Z[k], Zp[k]; err = np.abs(z - zp)
        true_set = z >= z.max() - M
        res = {'true': int(true_set.sum()), 'err_mean': float(err.mean()), 'err_max': float(err.max()), 'eps_mean': float(eps.mean()), 'viol': int((err > eps).sum())}
        for name, e in (('grp', eps), ('row', eps_row)):
            Lstar = (zp - e).max(); C = (zp + e) >= Lstar - M
            res['surv_' + name] = int(C.sum()); res['contain_' + name] = bool((C | ~true_set).all())
        # oracle: how many would survive with a hypothetical bound = 4x the actual max error
        res['top_eps'] = float(eps[z.argmax()])
        stats.append(res)
import json
S = {k: np.array([s[k] for s in stats]) for k in stats[0]}
print(f"true candidate set size: median {np.median(S['true']):.0f}, mean {S['true'].mean():.1f}, p99 {np.percentile(S['true'],99):.0f}, max {S['true'].max()}")
print(f"proxy error |z - z4|: mean {S['err_mean'].mean():.4f}, max over vocab (mean over positions) {S['err_max'].mean():.3f}; rigorous eps mean {S['eps_mean'].mean():.3f}; violations {S['viol'].sum()}")
for name in ('grp', 'row'):
    v = S['surv_' + name]
    print(f"bound={name}: survivors median {np.median(v):.0f}, mean {v.mean():.0f}, p90 {np.percentile(v,90):.0f}, p99 {np.percentile(v,99):.0f}, max {v.max()};  containment ok {S['contain_' + name].all()}")
np.save('val/head_hidden.npy', H.astype(np.float32))
