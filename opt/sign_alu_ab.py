#!/usr/bin/env python3
"""Is the sign-plane block screen ALU-bound? Times (serial chains, real MTP hidden states): the current kernel, a
read-only floor with the same access pattern, and a bit-plane popcount formulation.  usage: sign_alu_ab.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
from fastnano import draft as FD, topk as TK
H = np.load(OPT + '/val/mtp_hidden.npy'); xs = [mx.array(H[i]) for i in range(0, 640, 10)]; mx.eval(xs)
bits, params = FD.build_planes(head); V = head.weight.shape[0]; nblk = V // 64
k1, k3 = FD._kernels(FD.BLOCK, FD.NSEL)
def timeit(step, n=len(xs), reps=12):
    def chain():
        dep = mx.zeros((1,), dtype=mx.float32)
        for i in range(n): dep = step(i, dep)
        return dep
    mx.eval(chain()); best = 1e9
    for _ in range(reps):
        g = chain(); t0 = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t0)
    return best / n * 1e6
xin = lambda i, dep: xs[i] + 0 * dep.reshape(-1)[:1]
base = timeit(lambda i, dep: xin(i, dep)[:1])
run = lambda kk, ins: kk(inputs=ins, grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, nblk)], output_dtypes=[mx.float32])[0]
t_cur = timeit(lambda i, dep: run(k1, [xin(i, dep), bits, params])) - base
# floor: same loads (3 words per lane per row + params), trivial arithmetic
FLOOR = """
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint blk = thread_position_in_grid.x >> 5;
    const uint grp = lane >> 3;
    const device uint *wp = bits + size_t(blk) * (64 * 96) + lane * 3;
    const device float *pp = params + size_t(blk) * (64 * 8);
    float best = -INFINITY;
    const float x0 = x[lane];
    for (uint r = 0; r < 64; ++r) {
        const uint w = wp[0] ^ wp[1] ^ wp[2];
        const float val = simd_sum(pp[grp] * x0 + pp[4 + grp] * float(w & 255u));
        best = max(best, val);
        wp += 96; pp += 8;
    }
    if (lane == 0) out[blk] = best;
"""
kf = mx.fast.metal_kernel(name='ab_sign_floor', input_names=['x', 'bits', 'params'], output_names=['out'], source=FLOOR)
t_floor = timeit(lambda i, dep: run(kf, [xin(i, dep), bits, params])) - base
# floor without the per-row simd_sum (max of a lane-local value, one simd op per block)
FLOOR2 = FLOOR.replace("const float val = simd_sum(pp[grp] * x0 + pp[4 + grp] * float(w & 255u));", "const float val = pp[grp] * x0 + pp[4 + grp] * float(w & 255u);").replace("if (lane == 0) out[blk] = best;", "best = simd_max(best); if (lane == 0) out[blk] = best;")
kf2 = mx.fast.metal_kernel(name='ab_sign_floor2', input_names=['x', 'bits', 'params'], output_names=['out'], source=FLOOR2)
t_floor2 = timeit(lambda i, dep: run(kf2, [xin(i, dep), bits, params])) - base
# popcount formulation: NP magnitude planes for positive and negative x (planes input: [2*NP, 96] uint32)
def pop_src(NP):
    return """
    constexpr uint NP = %d;
    const uint lane = thread_position_in_threadgroup.x & 31u;
    const uint blk = thread_position_in_grid.x >> 5;
    const uint grp = lane >> 3;
    uint3 pl[2 * NP];
    for (uint b = 0; b < 2 * NP; ++b) pl[b] = uint3(planes[b * 96 + lane * 3], planes[b * 96 + lane * 3 + 1], planes[b * 96 + lane * 3 + 2]);
    const float sh = sums[lane];
    const float step = sums[32];
    const device uint *wp = bits + size_t(blk) * (64 * 96) + lane * 3;
    const device float *pp = params + size_t(blk) * (64 * 8);
    float best = -INFINITY;
    for (uint r = 0; r < 64; ++r) {
        const uint3 w = uint3(wp[0], wp[1], wp[2]);
        int3 acc = int3(0);
        #pragma unroll
        for (uint b = 0; b < NP; ++b) {
            acc += int3(popcount(w & pl[b])) << b;
            acc -= int3(popcount(w & pl[NP + b])) << b;
        }
        const float bsum = step * float(acc.x + acc.y + acc.z);
        const float val = simd_sum(pp[grp] * sh + pp[4 + grp] * bsum);
        best = max(best, val);
        wp += 96; pp += 8;
    }
    if (lane == 0) out[blk] = best;
""" % NP
def planes_for(x, NP, clamp_q=0.999):
    xn = np.array(x); mag = np.abs(xn); lim = np.quantile(mag, clamp_q); step = lim / (2 ** NP - 1)
    qv = np.minimum(np.rint(mag / step), 2 ** NP - 1).astype(np.uint32)
    pl = np.zeros((2 * NP, 96), dtype=np.uint32)
    for b in range(NP):
        bitsb = ((qv >> b) & 1).astype(bool)
        for sgn, off in ((xn >= 0, 0), (xn < 0, NP)):
            m = (bitsb & sgn).reshape(96, 32); pl[off + b] = (m * (1 << np.arange(32, dtype=np.uint64))).sum(1).astype(np.uint32)
    xq = np.sign(xn) * qv * step
    sums = np.concatenate([xq.reshape(32, 96).sum(1), [step]]).astype(np.float32)
    return mx.array(pl), mx.array(sums), xq
for NP in (4, 5, 6, 7):
    kp = mx.fast.metal_kernel(name=f'ab_sign_pop{NP}', input_names=['planes', 'sums', 'bits', 'params'], output_names=['out'], source=pop_src(NP))
    pre = [planes_for(x, NP) for x in xs]; mx.eval([p[0] for p in pre], [p[1] for p in pre])
    t = timeit(lambda i, dep: run(kp, [pre[i][0], pre[i][1] + 0 * dep.reshape(-1)[:1], bits, params])) - base
    # agreement with the float kernel fed the same quantized x, and block selection vs the current screen
    d = []; ov = []
    for i in range(0, len(xs), 8):
        a = run(kp, [pre[i][0], pre[i][1], bits, params]); b = run(k1, [mx.array(pre[i][2].astype(np.float32)), bits, params]); c = run(k1, [xs[i], bits, params]); mx.eval(a, b, c)
        d.append(float(mx.abs(a - b).max())); sa = set(np.array(TK.select_blocks(a)[0]).reshape(-1).tolist()); sc = set(np.array(TK.select_blocks(c)[0]).reshape(-1).tolist()); ov.append(len(sa & sc))
    print(f'popcount, {NP} magnitude planes: {t:6.1f} us; vs float kernel on the same quantized x: max |diff| {max(d):.3f}; selected blocks in common with the current screen: mean {np.mean(ov):.1f} / 64, min {min(ov)}', flush=True)
print(f'current sign screen {t_cur:6.1f} us | read-only floor {t_floor:6.1f} us | floor without the per-row simd_sum {t_floor2:6.1f} us (plane is {bits.nbytes/1e6:.0f} MB + params {params.nbytes/1e6:.0f} MB)')
