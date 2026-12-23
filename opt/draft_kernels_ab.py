#!/usr/bin/env python3
"""A/B of draft-head kernel variants on real MTP hidden states (serial chains): refine split across more simdgroups,
sign-flip formulation of the block screen.  usage: draft_kernels_ab.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
from fastnano import draft as FD, topk as TK
H = np.load(OPT + '/val/mtp_hidden.npy'); xs = [mx.array(H[i]) for i in range(0, 640, 10)]; mx.eval(xs)
bits, params = FD.build_planes(head); V = head.weight.shape[0]; nblk = V // 64
k1, k3 = FD._kernels(FD.BLOCK, FD.NSEL)
def timeit(step, n=len(xs), reps=10):
    def chain():
        dep = mx.zeros((1,), dtype=mx.float32)
        for i in range(n): dep = step(i, dep)
        return dep
    mx.eval(chain()); best = 1e9
    for _ in range(reps):
        g = chain(); t0 = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t0)
    return best / n * 1e6
pre = []
for x in xs:
    bm = k1(inputs=[x, bits, params], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, nblk)], output_dtypes=[mx.float32])[0]
    th = TK.select_blocks(bm)[1]; lg = k3(inputs=[bm, th, x, head.weight, head.scales, head.biases], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(V,)], output_dtypes=[mx.float32])[0]
    mx.eval(bm, th, lg); pre.append((bm, th, lg))
xin = lambda i, dep: xs[i] + 0 * dep.reshape(-1)[:1]
base = timeit(lambda i, dep: xin(i, dep)[:1])
t_k1 = timeit(lambda i, dep: k1(inputs=[xin(i, dep), bits, params], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, nblk)], output_dtypes=[mx.float32])[0]) - base
t_k3 = timeit(lambda i, dep: k3(inputs=[pre[i][0], pre[i][1], xin(i, dep), head.weight, head.scales, head.biases], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(V,)], output_dtypes=[mx.float32])[0]) - base
print(f'current: block screen {t_k1:6.1f} us, refine {t_k3:6.1f} us', flush=True)
# ---- refine split: PARTS simdgroups per block, each one a share of its rows
for parts in (2, 4, 8, 16):
    src = FD._REFINE_BLOCKS % {'BLOCK': 64}
    src = src.replace('const uint blk = thread_position_in_grid.x >> 5;', f'const uint sub = thread_position_in_grid.x >> 5;\n    const uint blk = sub / {parts}u;\n    const uint part = sub % {parts}u;\n    constexpr uint RPP = BLK / {parts}u;')
    src = src.replace('device float *o = out + size_t(blk) * BLK;', 'device float *o = out + size_t(blk) * BLK + part * RPP;')
    src = src.replace('for (uint i = lane; i < BLK; i += 32) o[i] = -INFINITY;', 'for (uint i = lane; i < RPP; i += 32) o[i] = -INFINITY;')
    src = src.replace('for (uint rr = 0; rr < BLK; rr += 2) {', 'for (uint rr = 0; rr < RPP; rr += 2) {')
    src = src.replace('const size_t base = size_t(blk) * BLK + rr;', 'const size_t base = size_t(blk) * BLK + part * RPP + rr;')
    kk = mx.fast.metal_kernel(name=f'ab_refine_p{parts}', input_names=['bm', 'theta', 'x', 'weight', 'scales', 'biases'], output_names=['out'], source=src)
    f = lambda i, dep, kk=kk, parts=parts: kk(inputs=[pre[i][0], pre[i][1], xin(i, dep), head.weight, head.scales, head.biases], grid=(32 * nblk * parts, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(V,)], output_dtypes=[mx.float32])[0]
    same = all(np.array(f(i, mx.zeros((1,)))).tobytes() == np.array(pre[i][2]).tobytes() for i in range(0, len(xs), 4))
    print(f'refine with {parts:2d} simdgroups per block: {timeit(f) - base:6.1f} us; bit-identical logits: {same}', flush=True)
# ---- block screen by sign flip: sum of +-x instead of selecting
flip = FD._SIGN_BLOCKMAX % {'BLOCK': 64}
old = """                const bool4 sel = (uint4(w >> (4 * q)) & uint4(1u, 2u, 4u, 8u)) != uint4(0u);
                accv += select(float4(0.0f), hv[k * 8 + q], sel);"""
assert old in flip
new = """                const uint4 sgn = (uint4(w >> (4 * q)) << uint4(31u, 30u, 29u, 28u)) & uint4(0x80000000u);
                accv += as_type<float4>(as_type<uint4>(hv[k * 8 + q]) ^ sgn);"""
flip = flip.replace(old, new).replace('const float val = simd_sum(pp[grp] * sh + pp[4 + grp] * b);', 'const float val = simd_sum(pp[grp] * sh + pp[4 + grp] * (0.5f * (sh - b)));')
kf = mx.fast.metal_kernel(name='ab_sign_flip', input_names=['x', 'bits', 'params'], output_names=['out'], source=flip)
ff = lambda i, dep: kf(inputs=[xin(i, dep), bits, params], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, nblk)], output_dtypes=[mx.float32])[0]
d = [float(mx.abs(ff(i, mx.zeros((1,))) - pre[i][0]).max()) for i in range(0, len(xs), 8)]
same_sel = all(np.array(TK.select_blocks(ff(i, mx.zeros((1,))))[0]).tolist() == np.array(TK.select_blocks(pre[i][0])[0]).tolist() for i in range(0, len(xs), 8))
print(f'block screen by sign flip: {timeit(ff) - base:6.1f} us; max |score diff| {max(d):.2e}; same 64 blocks in the same order: {same_sel}')
