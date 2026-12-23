#!/usr/bin/env python3
"""Does one long-lived GPU dispatch that walks several dependent stages itself (work claimed through atomics) beat the
same stages issued as separate dependent dispatches?  Stages = real 8-bit wqkv_gate matrices (56.6 MB each), stage s+1
reads the first 3072 outputs of stage s.

  python persist_test.py MODEL [NTG ...]
"""
import os, sys, time, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
mats = []
for layer in lm.model.layers:
    if layer.is_linear_attention:
        q = layer.linear_attn.wqkv_gate if hasattr(layer, 'linear_attn') else None
        if q is None:
            for name in ('mixer', 'attn', 'self_attn', 'gdp'):
                m = getattr(layer, name, None)
                if m is not None and hasattr(m, 'wqkv_gate'):
                    q = m.wqkv_gate; break
        mats.append((q.weight, q.scales, q.biases))
print(f'{len(mats)} matrices, weight {mats[0][0].shape} {mats[0][0].dtype}, scales {mats[0][1].shape} {mats[0][1].dtype}', flush=True)
NST = 8
ROWS, K = mats[0][0].shape[0], 3072
RPI = 8                        # rows per work item
ITEMS = ROWS // RPI
TG = 64
BATCH = int(os.environ.get('BATCH', '4'))     # items claimed per atomic

ITEM = """
// one work item = 8 output rows (MLX qmv_fast layout: 2 simdgroups x 4 rows, lanes take 8 columns of each 256-column block)
inline void do_item(const device uint* w, const device bfloat16_t* sc, const device bfloat16_t* bi, const device float* x,
                    device float* y, uint item, uint tid) {
    const uint lane = tid & 31u;
    const uint sg = (tid >> 5) & 1u;
    const uint row0 = item * 8u + sg * 4u;
    const device uint* wr = w + size_t(row0) * 768 + lane * 2;
    const device bfloat16_t* sr = sc + size_t(row0) * 48 + (lane >> 3);
    const device bfloat16_t* br = bi + size_t(row0) * 48 + (lane >> 3);
    const device float4* x4 = (const device float4*)x + lane * 2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < 12; ++k) {
        const float4 xa = x4[k * 64];
        const float4 xb = x4[k * 64 + 1];
        const float4 t = xa + xb;
        const float sum = (t.x + t.y) + (t.z + t.w);
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const device uint* p = wr + r * 768 + k * 64;
            const float4 ca = float4(as_type<uchar4>(p[0]));
            const float4 cb = float4(as_type<uchar4>(p[1]));
            acc[r] += float(sr[r * 48 + k * 4]) * (dot(ca, xa) + dot(cb, xb)) + float(br[r * 48 + k * 4]) * sum;
        }
    }
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) y[row0 + r] = v;
    }
}
"""

single = mx.fast.metal_kernel(
    name='pt_single', input_names=['x', 'w', 'sc', 'bi'], output_names=['y'], header=ITEM,
    source="""
    const uint tid = thread_position_in_threadgroup.x;
    const uint item = threadgroup_position_in_grid.x;
    do_item(w, sc, bi, x, y, item, tid);
""")

def persistent_source(nst):
    wsel = ' '.join(f'if (s == {i}u) {{ w = w{i}; sc = s{i}; bi = b{i}; }}' for i in range(nst))
    return f"""
    constexpr uint NST = {nst}u;
    constexpr uint ITEMS = {ITEMS}u;
    constexpr uint ROWS = {ROWS}u;
    constexpr uint BATCH = {BATCH}u;
    constexpr uint CAP = 4000000u;
    const uint tid = thread_position_in_threadgroup.x;
    device atomic_uint* c = (device atomic_uint*)ctl;          // [0..NST) next item, [16..16+NST) items done, [63] error
    device float* yf = (device float*)y;
    threadgroup uint cur;
    for (uint s = 0; s < NST; ++s) {{
        if (s > 0) {{
            uint spins = 0;
            while (atomic_load_explicit(&c[16 + s - 1], memory_order_relaxed) < ITEMS) {{
                if (++spins > CAP) {{ atomic_store_explicit(&c[63], 1u, memory_order_relaxed); break; }}
            }}
        }}
        const device float* xin = (s == 0) ? (const device float*)x : (const device float*)(yf + size_t(s - 1) * ROWS);
        const device uint* w = w0; const device bfloat16_t* sc = s0; const device bfloat16_t* bi = b0;
        {wsel}
        device float* yo = yf + size_t(s) * ROWS;
        for (uint guard = 0; guard < ITEMS / BATCH + 1u; ++guard) {{
            if (tid == 0) cur = atomic_fetch_add_explicit(&c[s], BATCH, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint first = cur;
            if (first >= ITEMS) break;
            for (uint i = 0; i < BATCH; ++i) {{
                do_item(w, sc, bi, xin, yo, first + i, tid);
            }}
            threadgroup_barrier(mem_flags::mem_device);
            if (tid == 0) atomic_fetch_add_explicit(&c[16 + s], BATCH, memory_order_relaxed);
        }}
    }}
"""

names = ['x'] + [f'w{i}' for i in range(NST)] + [f's{i}' for i in range(NST)] + [f'b{i}' for i in range(NST)]
persist = mx.fast.metal_kernel(name=f'pt_persist{NST}', input_names=names, output_names=['ctl', 'y'], header=ITEM,
                               source=persistent_source(NST), atomic_outputs=True)

def chain_single(x, group):
    ys = []
    for (w, s, b) in group:
        y = single(inputs=[x, w, s, b], grid=(TG * ITEMS, 1, 1), threadgroup=(TG, 1, 1), output_shapes=[(ROWS,)], output_dtypes=[mx.float32])[0]
        ys.append(y); x = y[:K]
    return ys

def chain_persist(x, group, ntg):
    ws = [g[0] for g in group]; ss = [g[1] for g in group]; bs = [g[2] for g in group]
    ctl, y = persist(inputs=[x] + ws + ss + bs, grid=(TG * ntg, 1, 1), threadgroup=(TG, 1, 1),
                     output_shapes=[(64,), (NST, ROWS)], output_dtypes=[mx.uint32, mx.uint32], init_value=0)
    return ctl, y.view(mx.float32)

def chain_mlx(x, group):
    ys = []
    for (w, s, b) in group:
        y = mx.quantized_matmul(x.astype(mx.bfloat16)[None], w, s, b, transpose=True, group_size=64, bits=8)[0]
        ys.append(y); x = y[:K].astype(mx.float32)
    return ys

x0 = (mx.random.normal((K,)) * 0.5).astype(mx.float32); mx.eval(x0)
groups = [mats[i:i + NST] for i in range(0, len(mats), NST)]

# correctness on the first group
ref = chain_single(x0, groups[0]); mx.eval(*ref)
ctl, y = chain_persist(x0, groups[0], 256); mx.eval(ctl, y)
for i in range(NST): print('  stage', i, 'max abs diff', float(mx.abs(y[i] - ref[i]).max()), 'ref max', float(mx.abs(ref[i]).max()))
c = np.asarray(ctl)
err = max(float(mx.abs(y[i] - ref[i]).max()) for i in range(NST))
print('persistent vs single-stage chain: max abs diff', err, '| items claimed per stage', c[:NST].tolist(), 'done', c[16:16 + NST].tolist(), 'error flag', int(c[63]), flush=True)
m = chain_mlx(x0, groups[0]); mx.eval(*m)
print('single-stage vs mx.quantized_matmul (float32 vs bf16 path): rel diff stage 0', float(mx.abs(m[0].astype(mx.float32) - ref[0]).max() / mx.abs(ref[0]).max()), flush=True)

def bench(fn, reps=12):
    ts = []
    for _ in range(reps):
        outs = []
        x = x0
        t0 = time.perf_counter()
        for g in groups:                        # all 32 matrices, each group continues from the previous one
            o = fn(x, g); outs.append(o[-1] if isinstance(o, list) else o[1][-1])
            x = outs[-1][:K].astype(mx.float32)
        mx.eval(*outs)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[0], ts[len(ts) // 2]

ntgs = [int(a) for a in sys.argv[2:]] or [40, 80, 160, 320, 640, 1280]
for rnd in range(2):
    b, med = bench(chain_mlx); print(f'round {rnd}: mx.quantized_matmul x32 dependent        best {b:6.3f} ms  median {med:6.3f}  ({b / 32 * 1e3:.1f} us/stage)', flush=True)
    b, med = bench(chain_single); print(f'round {rnd}: own kernel, 32 dependent dispatches      best {b:6.3f} ms  median {med:6.3f}  ({b / 32 * 1e3:.1f} us/stage)', flush=True)
    for ntg in ntgs:
        b, med = bench(lambda x, g: chain_persist(x, g, ntg)); print(f'round {rnd}: persistent, 4 dispatches of 8 stages, {ntg:5d} threadgroups  best {b:6.3f} ms  median {med:6.3f}  ({b / 32 * 1e3:.1f} us/stage)', flush=True)
