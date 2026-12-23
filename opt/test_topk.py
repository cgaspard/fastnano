"""fastnano/topk.py against oMLX's fused top-k: ids and values, real head outputs and adversarial rows; then timing.
usage: test_topk.py MODEL"""
import os, sys, time, numpy as np, mlx.core as mx
OPT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, OPT)
from omlx.patches.mistral_large5.loading import load
from omlx.utils.sampling import fused_topk_logprobs
from fastnano import topk as TK, draft as FD
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model; head = lm.lm_head
hh = np.load(OPT + '/val/head_hidden.npy'); N = min(len(hh), int(os.environ.get('N', 600)))
V = head.weight.shape[0]
def cmp(lp):
    i0, v0 = fused_topk_logprobs(lp, 64, normalize=False); i1, v1 = TK.top64(lp); mx.eval(i0, v0, i1, v1)
    a, b = np.array(v0), np.array(v1)
    return bool((np.array(i0) == np.array(i1).astype(np.int64)).all()), bool((a == b).all() or (a.tobytes() == b.tobytes()))
rows_checked = bad_i = bad_v = tied = 0
main = []
for a in range(0, N, 3):
    x = mx.array(hh[a:a + 3]).astype(mx.bfloat16)
    lg = mx.quantized_matmul(x, head.weight, head.scales, head.biases, transpose=True, group_size=64, bits=8)   # bf16: many ties
    lp32 = lg.astype(mx.float32); lsm = lp32 - mx.logsumexp(lp32, axis=-1, keepdims=True)
    for lp in (lp32, lsm, lp32[:1], lsm[:2]):
        oi, ov = cmp(lp); bad_i += (not oi); bad_v += (not ov); rows_checked += lp.shape[0]
        t = np.array(TK.top64(lp)[1]); tied += int(sum(len(set(r.tolist())) < 64 for r in t))
    if a < 64 * 3: main.append(lsm[0])
print(f'real head outputs: {rows_checked} rows ({tied} with tied values in the top 64): calls with different ids {bad_i}, different values {bad_v}')
# draft-head rows (-inf outside 4096 tokens) and the block-maximum threshold of the draft screen
bits, params = FD.build_planes(head); k1, k3 = FD._kernels(FD.BLOCK, FD.NSEL); nblk = V // FD.BLOCK
bad_i = bad_v = bad_t = n = 0; drafts = []
for a in range(0, N, 5):
    x = mx.array(hh[a].astype(np.float32))
    bm = k1(inputs=[x, bits, params], grid=(32 * nblk, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(nblk,)], output_dtypes=[mx.float32])[0]
    th0 = fused_topk_logprobs(bm[None], FD.NSEL, normalize=False)[1][0, FD.NSEL - 1:]
    th1 = TK.select_blocks(bm[None])[1]
    mx.eval(th0, th1); bad_t += int(np.array(th0).tobytes() != np.array(th1).tobytes())
    lg = FD.draft_logits(head, x)[None]; lsm = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    for lp in (lg, lsm):
        oi, ov = cmp(lp); bad_i += (not oi); bad_v += (not ov); n += 1
    if len(drafts) < 64: drafts.append((bm, lsm[0]))
print(f'draft-head rows: {n} calls: different ids {bad_i}, different values {bad_v}; block threshold differs {bad_t} of {N // 5 + (N % 5 > 0)}')
bad_i = bad_v = n = 0
mx.random.seed(7)
for trial in range(120):
    r = 1 + trial % 3
    kind = trial % 6
    if kind == 0: z = mx.round(mx.random.normal((r, V)) * 3)                          # heavy ties
    elif kind == 1: z = mx.round(mx.random.normal((r, V)) * 300) / 16                 # some ties
    elif kind == 2: z = mx.where(mx.random.uniform(shape=(r, V)) < 0.999, -float('inf'), mx.round(mx.random.normal((r, V)) * 4))   # ~260 finite
    elif kind == 3: z = mx.zeros((r, V)) + (trial % 5)                                # all equal
    elif kind == 4: z = mx.where(mx.arange(V)[None] // 1024 == (trial * 37) % 256, mx.random.normal((r, V)) + 9, mx.random.normal((r, V)))  # winners in one group
    else: z = mx.where(mx.arange(V)[None] < 40, 5.0, -float('inf')) + mx.zeros((r, V))   # fewer than 64 finite values
    z = z.astype(mx.float32); oi, ov = cmp(z); bad_i += (not oi); bad_v += (not ov); n += 1
print(f'adversarial rows: {n} calls: different ids {bad_i}, different values {bad_v}')

def timeit(step, n=64, reps=12):
    def chain():
        dep = mx.zeros((1,), dtype=mx.float32)
        for i in range(n): dep = step(i, dep)
        return dep
    mx.eval(chain()); best = 1e9
    for _ in range(reps):
        g = chain(); t0 = time.perf_counter(); mx.eval(g); best = min(best, time.perf_counter() - t0)
    return best / n * 1e6
for rows in (1, 2, 3):
    mk = lambda i, dep: mx.stack([main[(i + r) % 64] for r in range(rows)]) + 0 * dep.reshape(-1)[:1]
    base = timeit(lambda i, dep: mk(i, dep).reshape(-1)[:1])
    old = timeit(lambda i, dep: fused_topk_logprobs(mk(i, dep), 64, normalize=False)[1])
    new = timeit(lambda i, dep: TK.top64(mk(i, dep))[1])
    a = timeit(lambda i, dep: TK.block_max(mk(i, dep))[1])
    b = timeit(lambda i, dep: TK.select_blocks(*TK.block_max(mk(i, dep)))[1])
    print(f'{rows} x {V}: input build {base:6.1f} us | oMLX top-k {old - base:6.1f} | fast top64 {new - base:6.1f}  (block max {a - base:5.1f}, + select {b - a:5.1f}, + tokens {new - b:5.1f})')
base = timeit(lambda i, dep: (drafts[i][0] + 0 * dep[:1])[:1])
old = timeit(lambda i, dep: fused_topk_logprobs((drafts[i][0] + 0 * dep[:1])[None], 64, normalize=False)[1][0, 63:])
new = timeit(lambda i, dep: TK.select_blocks((drafts[i][0] + 0 * dep[:1])[None])[1])
print(f'1 x 4096 block threshold: input build {base:6.1f} us | oMLX top-k {old - base:6.1f} | group max + select {new - base:6.1f}')
