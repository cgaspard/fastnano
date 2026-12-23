#!/usr/bin/env python3
"""Strictly sequential cost of the routed-expert kernels on the real inputs of one verify pass.

Every kernel gets an extra, unread input that is the previous call's output, so MLX puts a memory barrier between
consecutive calls exactly as inside the real pass (no overlap between layers).    python seq_bench.py MODEL [ROWS]"""
import os, sys, time, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mistral_large5 import language as L
from omlx.patches.mlx_lm_mtp import batch_generator as bg
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
from fastnano import overlay, kernels as K
overlay.install(lm, verbose=False)
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 2

REC = []
orig_switch = overlay._switch_call
def spy(self, x, indices, scores=None, weighted_sum=False):
    if spy.on:
        mx.eval(x, indices, scores)
        t = overlay._W2T[id(self)]
        REC.append(dict(x=x, idx=indices, sc=scores, w=self.w1.weight, s=self.w1.scales, wt=t[0], st=t[1], lim=self.clamp_scale))
    return orig_switch(self, x, indices, scores, weighted_sum)
spy.on = False
type(lm.model.layers[3].mlp.switch_mlp).__call__ = spy
L.MistralLarge5DecoderLayer._verify_gdp = lambda self, streams, cache, sink: self._forward(streams, None, cache, None, sink)[0]
ids = np.load(HERE + '/val/gen_story.npy').tolist()
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits)
spy.on = True
r = bg._call_backbone_captured(lm, mx.array([ids[256:256 + ROWS]]), cache, n_confirmed=1); mx.eval(r[0], r[1])
spy.on = False
print(f'{len(REC)} routed-expert calls recorded, x {REC[0]["x"].shape}, indices {REC[0]["idx"].shape}', flush=True)

def kern(name, inputs, outputs, source, header=K._HEADER + K._E8X4):
    return mx.fast.metal_kernel(name=name, input_names=list(inputs) + ['dep'], output_names=list(outputs), source=source, header=header, ensure_row_contiguous=True)

K_W1 = kern('sq_w1', ('x', 'weight', 'scales', 'indices', 'limit'), ('out', 'mask'), K._RELU2_MASK)
def w1(r, dep):
    slots = r['idx'].size
    return K_W1(inputs=[r['x'], r['w'], r['s'], r['idx'], mx.array([r['lim']], dtype=mx.float32), dep], grid=(128 * 128, slots, 1), threadgroup=(128, 1, 1),
                output_shapes=[(slots, 4096), (slots, 128)], output_dtypes=[mx.bfloat16, mx.uint32])
def make_w2s(nb):
    k = kern(f'sq_w2s_nb{nb}', ('h', 'mask', 'wt', 'st', 'indices', 'scores'), ('partial',), K._W2T_SPARSE_V2 % {'NB': nb})
    def f(r, h, mask, dep):
        m = r['idx'].shape[0] * r['idx'].shape[1]; g = 128 // nb
        return k(inputs=[h, mask, r['wt'], r['st'], r['idx'], r['sc'], dep], grid=(32 * g, m * 10, 1), threadgroup=(32, 1, 1),
                 output_shapes=[(m * 10 * g, 768)], output_dtypes=[mx.float32])[0]
    return f
def make_red(n):
    k = kern(f'sq_red_{n}', ('partial',), ('out',), K._REDUCE_STREAM % {'N': n})
    threads = max(64, ((n + 31) // 32) * 32)
    def f(partial, m, dep):
        return k(inputs=[partial, dep], grid=(threads, 768 // 64, m), threadgroup=(threads, 1, 1), output_shapes=[(1, m, 768)], output_dtypes=[mx.bfloat16])[0]
    return f

ZERO = mx.zeros((4,), dtype=mx.float32); mx.eval(ZERO)
def timeit(build, reps=12, loops=6):
    def graph():
        dep = ZERO; outs = None
        for _ in range(loops):
            for r in REC:
                dep = build(r, dep)
        return dep
    mx.eval(graph()); best = 1e9
    for _ in range(reps):
        g = graph(); t = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t)
    return best / (loops * len(REC)) * 1e6

# recorded intermediates per layer
m = REC[0]['idx'].shape[0] * REC[0]['idx'].shape[1]
for r in REC:
    r['h'], r['mask'] = w1(r, ZERO); mx.eval(r['h'], r['mask'])
    for nb in (1, 2, 4, 8):
        r[f'p{nb}'] = make_w2s(nb)(r, r['h'], r['mask'], ZERO); mx.eval(r[f'p{nb}'])
live = float(np.mean([np.unpackbits(np.array(r['mask']).view(np.uint8)).mean() for r in REC]))
print(f'live hidden units {100 * live:.1f}%  ({live * 4096:.0f} of 4096 per slot)')
print(f'w1 alone                    {timeit(lambda r, dep: w1(r, dep)[1]):7.1f} us/call   (reads {r["idx"].size * 1.67:.1f} MB -> {r["idx"].size * 1.67 / 520e3 * 1e6:.0f} us at 520 GB/s)')
for nb in (1, 2, 4, 8):
    f = make_w2s(nb); n = 10 * (128 // nb)
    t_s = timeit(lambda r, dep: f(r, r['h'], r['mask'], dep))
    line = f'nb={nb}: sparse kernel alone {t_s:6.1f} us'
    if n <= 1024:
        red = make_red(n)
        t_r = timeit(lambda r, dep: red(r[f'p{nb}'], m, dep))
        t_b = timeit(lambda r, dep: red(f(r, r['h'], r['mask'], dep), m, ZERO))
        def full(r, dep):
            h, mask = w1(r, dep); return red(f(r, h, mask, ZERO), m, ZERO)
        t_f = timeit(full)
        line += f' | reduce alone {t_r:6.1f} us | sparse+reduce {t_b:6.1f} us | w1+sparse+reduce {t_f:6.1f} us'
    print(line, flush=True)

# ---------------------------------------------------------------------------------------------------------------------
# decode variants for the sparse kernel (same fma order -> must be bit-identical to the current kernel)
def lut_header():
    vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    f = lambda n: (-1.0 if n & 8 else 1.0) * vals[n & 7] / 16384.0
    ent = ', '.join(f'float2({f(b & 15)!r}f, {f(b >> 4)!r}f)' for b in range(256))
    return f'constant float2 FP4_LUT[256] = {{ {ent} }};\n' + """
inline void fp4x8_lut(uint word, thread float4 &lo, thread float4 &hi) {
    lo = float4(FP4_LUT[word & 255u], FP4_LUT[(word >> 8) & 255u]);
    hi = float4(FP4_LUT[(word >> 16) & 255u], FP4_LUT[word >> 24]);
}
inline void fp4x8_f32(uint word, thread float4 &lo, thread float4 &hi) {
    // nibble -> float32 bits: sign at 31, (e1 e0 m) at 24..22  = value * 2^-126 (subnormal for e = 0); scaled back by 2^112 -> value * 2^-14
    const uint4 s = uint4(28u, 24u, 20u, 16u);
    const uint4 a = uint4(word) << s;                       // nibbles 0..3 at the top
    const uint4 b = uint4(word) << (s - uint4(16u));        // nibbles 4..7 at the top
    const uint4 fa = (a & uint4(0x80000000u)) | ((a >> uint4(6u)) & uint4(0x01C00000u));
    const uint4 fb = (b & uint4(0x80000000u)) | ((b >> uint4(6u)) & uint4(0x01C00000u));
    lo = as_type<float4>(fa) * 0x1p112f;
    hi = as_type<float4>(fb) * 0x1p112f;
}
"""
HDR2 = K._HEADER + K._E8X4 + lut_header()
if os.environ.get('VARIANTS', '1') == '1':
    for tag, fn in (('lut', 'fp4x8_lut'), ('f32', 'fp4x8_f32')):
        for nb in (4, 2):
            src = (K._W2T_SPARSE_V2 % {'NB': nb}).replace('fp4x8(', fn + '(')
            try:
                k = kern(f'sq_w2s_{tag}_nb{nb}', ('h', 'mask', 'wt', 'st', 'indices', 'scores'), ('partial',), src, header=HDR2)
                def f(r, h, mask, dep, k=k, nb=nb):
                    g = 128 // nb
                    return k(inputs=[h, mask, r['wt'], r['st'], r['idx'], r['sc'], dep], grid=(32 * g, m * 10, 1), threadgroup=(32, 1, 1),
                             output_shapes=[(m * 10 * g, 768)], output_dtypes=[mx.float32])[0]
                same = all(bool(mx.all(f(r, r['h'], r['mask'], ZERO) == r[f'p{nb}']).item()) for r in REC)
                t_s = timeit(lambda r, dep: f(r, r['h'], r['mask'], dep))
                print(f'{tag} decode nb={nb}: sparse kernel alone {t_s:6.1f} us   bit-identical partials: {same}', flush=True)
            except Exception as e:
                print(tag, nb, 'failed:', str(e)[:300])

# ---------------------------------------------------------------------------------------------------------------------
# What bounds the sparse kernel? same arithmetic, but (a) every column read hits the same 384 bytes, (b) no partial write
if os.environ.get('DIAG', '1') == '1':
    base = K._W2T_SPARSE_V2 % {'NB': 4}
    variants = {
        'same column, same scales (no memory traffic)': base.replace('wcol + size_t(j) * 96', 'wcol + size_t(j & 0u) * 96').replace('srow + size_t(b) * 192', 'srow + size_t(b & 0u) * 192'),
        'same column, real scales': base.replace('wcol + size_t(j) * 96', 'wcol + size_t(j & 0u) * 96'),
        'real columns, same scales': base.replace('srow + size_t(b) * 192', 'srow + size_t(b & 0u) * 192'),
        'real reads, one store per lane': base.replace('o[0] = a0 * sc; o[1] = a1 * sc; o[2] = a2 * sc; o[3] = a3 * sc; o[4] = a4 * sc; o[5] = a5 * sc;', 'o[0] = (a0 + a1 + a2 + a3 + a4 + a5) * sc;'),
        'no column loop (mask scan + scales + stores only)': base.replace('} while (m != 0u);', 'm = 0u; } while (m != 0u);'),
    }
    for tag, src in variants.items():
        k = kern('sq_diag_' + str(abs(hash(tag)) % 100000), ('h', 'mask', 'wt', 'st', 'indices', 'scores'), ('partial',), src)
        def f(r, h, mask, dep, k=k):
            return k(inputs=[h, mask, r['wt'], r['st'], r['idx'], r['sc'], dep], grid=(32 * 32, m * 10, 1), threadgroup=(32, 1, 1),
                     output_shapes=[(m * 10 * 32, 768)], output_dtypes=[mx.float32])[0]
        print(f'diag: {tag:52s} {timeit(lambda r, dep: f(r, r["h"], r["mask"], dep)):6.1f} us', flush=True)

if os.environ.get('DIAG', '1') == '1':
    v = {
        'w1: every threadgroup reads the same 12 KB (compute only)': K._RELU2_MASK.replace('const size_t exp_row_base = size_t(expert) * 4096 + row_base;', 'const size_t exp_row_base = size_t(expert & 0u) * 4096 + lrow;'),
        'w1: all slots read expert 0 (1.67 MB, shared)': K._RELU2_MASK.replace('const size_t exp_row_base = size_t(expert) * 4096 + row_base;', 'const size_t exp_row_base = size_t(expert & 0u) * 4096 + row_base;'),
    }
    for tag, src in v.items():
        k = kern('sq_w1diag_' + str(abs(hash(tag)) % 100000), ('x', 'weight', 'scales', 'indices', 'limit'), ('out', 'mask'), src)
        def f(r, dep, k=k):
            slots = r['idx'].size
            return k(inputs=[r['x'], r['w'], r['s'], r['idx'], mx.array([r['lim']], dtype=mx.float32), dep], grid=(128 * 128, slots, 1), threadgroup=(128, 1, 1),
                     output_shapes=[(slots, 4096), (slots, 128)], output_dtypes=[mx.bfloat16, mx.uint32])[1]
        print(f'diag: {tag:60s} {timeit(f):6.1f} us', flush=True)
    # dedup variant in the same harness
    kd = kern('sq_w1dd', ('x', 'weight', 'scales', 'indices', 'limit', 'nsl'), ('out', 'mask'), K._RELU2_MASK_DD)
    def fdd(r, dep):
        slots = r['idx'].size
        return kd(inputs=[r['x'], r['w'], r['s'], r['idx'], mx.array([r['lim']], dtype=mx.float32), mx.array([slots], dtype=mx.uint32), dep],
                  grid=(128 * 128, slots, 1), threadgroup=(128, 1, 1), output_shapes=[(slots, 4096), (slots, 128)], output_dtypes=[mx.bfloat16, mx.uint32])[1]
    shared = np.mean([1 - len(set(np.array(r['idx']).reshape(-1).tolist())) / r['idx'].size for r in REC])
    print(f'diag: w1 pair-sharing kernel (reads {100 * shared:.1f}% fewer experts here)                 {timeit(fdd):6.1f} us', flush=True)

# ---------------------------------------------------------------------------------------------------------------------
# w1: cheaper decode, and pair sharing with ONE decode for both tokens
if os.environ.get('W1VAR', '1') == '1':
    LUTH = K._HEADER + K._E8X4 + lut_header() + """
inline void acc8_lut(uint word, float4 lo, float4 hi, thread float4 &s) {
    s = fma(lo, float4(FP4_LUT[word & 255u], FP4_LUT[(word >> 8) & 255u]), s);
    s = fma(hi, float4(FP4_LUT[(word >> 16) & 255u], FP4_LUT[word >> 24]), s);
}
inline float dot32_lut(uint4 w, float4 a0, float4 a1, float4 a2, float4 a3, float4 a4, float4 a5, float4 a6, float4 a7) {
    float4 s = float4(0.0f);
    acc8_lut(w.x, a0, a1, s); acc8_lut(w.y, a2, a3, s); acc8_lut(w.z, a4, a5, s); acc8_lut(w.w, a6, a7, s);
    return (s.x + s.y) + (s.z + s.w);
}
// both tokens from one decode of the 32 weights (same per-token arithmetic as dot32_fp4_f4)
inline void dot32_pair(uint4 w, const thread float4* a, const thread float4* b, thread float &da, thread float &db) {
    float4 sa = float4(0.0f), sb = float4(0.0f);
    float4 lo, hi;
    fp4x8(w.x, lo, hi); sa = fma(a[0], lo, sa); sa = fma(a[1], hi, sa); sb = fma(b[0], lo, sb); sb = fma(b[1], hi, sb);
    fp4x8(w.y, lo, hi); sa = fma(a[2], lo, sa); sa = fma(a[3], hi, sa); sb = fma(b[2], lo, sb); sb = fma(b[3], hi, sb);
    fp4x8(w.z, lo, hi); sa = fma(a[4], lo, sa); sa = fma(a[5], hi, sa); sb = fma(b[4], lo, sb); sb = fma(b[5], hi, sb);
    fp4x8(w.w, lo, hi); sa = fma(a[6], lo, sa); sa = fma(a[7], hi, sa); sb = fma(b[6], lo, sb); sb = fma(b[7], hi, sb);
    da = (sa.x + sa.y) + (sa.z + sa.w); db = (sb.x + sb.y) + (sb.z + sb.w);
}
"""
    def w1_kernel(tag, src, extra=()):
        k = kern('sq_w1v_' + tag, ('x', 'weight', 'scales', 'indices', 'limit') + tuple(extra), ('out', 'mask'), src, header=LUTH)
        def f(r, dep, k=k):
            slots = r['idx'].size
            ins = [r['x'], r['w'], r['s'], r['idx'], mx.array([r['lim']], dtype=mx.float32)] + ([mx.array([slots], dtype=mx.uint32)] if extra else []) + [dep]
            return k(inputs=ins, grid=(128 * 128, slots, 1), threadgroup=(128, 1, 1), output_shapes=[(slots, 4096), (slots, 128)], output_dtypes=[mx.bfloat16, mx.uint32])
        return f
    COMPUTE_ONLY = ('const size_t exp_row_base = size_t(expert) * 4096 + row_base;', 'const size_t exp_row_base = size_t(expert & 0u) * 4096 + lrow;')
    lut_src = K._RELU2_MASK.replace('dot32_fp4_f4(', 'dot32_lut(')
    pair_src = K._RELU2_MASK_DD
    a = pair_src.index('        if (two) {\n            const float4 b0'); b = pair_src.index('        } else {', a)
    pair_src = pair_src[:a] + '''        if (two) {
            float4 av[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            float4 bv[8];
            #pragma unroll
            for (uint q = 0; q < 8; ++q) bv[q] = float4(xb_sh[g][q]);
            #pragma unroll
            for (uint r = 0; r < R_PER_LG; ++r) {
                const size_t idx = (exp_row_base + r) * 24 + g;
                const uint4 w = w4[idx];
                const float scale = e8m0_to_float(uint(scales[idx]));
                float da, db;
                dot32_pair(w, av, bv, da, db);
                acc[r] = fma(da * 16384.0f, scale, acc[r]);
                accb[r] = fma(db * 16384.0f, scale, accb[r]);
            }
''' + pair_src[b:]
    ref = [w1(r, ZERO) for r in REC]; mx.eval(ref)
    for tag, src, extra in (('lut', lut_src, ()), ('lut_compute_only', lut_src.replace(*COMPUTE_ONLY), ()), ('pair_shared_decode', pair_src, ('nsl',)),
                            ('pair_lut', pair_src.replace('fp4x8(', 'fp4x8_lut('), ('nsl',))):
        try:
            f = w1_kernel(tag, src, extra)
            t = timeit(lambda r, dep: f(r, dep)[1])
            same = ''
            if 'compute_only' not in tag:
                outs = [f(r, ZERO) for r in REC]; mx.eval(outs)
                same = f'  bit-identical: {all(bool(mx.all(o[0] == q[0]).item()) and bool(mx.all(o[1] == q[1]).item()) for o, q in zip(outs, ref))}'
            print(f'w1 variant {tag:22s} {t:6.1f} us{same}', flush=True)
        except Exception as e:
            print('w1 variant', tag, 'failed:', str(e)[:400])
