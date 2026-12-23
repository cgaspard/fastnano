#!/usr/bin/env python3
import sys, time, numpy as np, mlx.core as mx
sys.path.insert(0, '.')
from omlx.patches.mistral_large5.loading import load
from fastnano import draft as FD
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=False, load_vision=False); lm = model.language_model
H = np.load('val/head_hidden.npy'); head = lm.lm_head
bits, params = FD.build_planes(head); k1, k3 = FD._kernels(FD.BLOCK, FD.NSEL)
from omlx.utils.sampling import fused_topk_logprobs
def bench(fn, n=80):
    ts = []
    for i in range(n + 5):
        x = mx.array(H[(i * 7) % 600]).astype(mx.float32); mx.eval(x)
        t = time.perf_counter(); out = fn(x); mx.eval(out); dt = time.perf_counter() - t
        if i >= 5: ts.append(dt)
    return np.percentile(ts, 25) * 1e3
base = bench(lambda x: x.sum())
s1 = lambda x: k1(inputs=[x, bits, params], grid=(32 * 4096, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(4096,)], output_dtypes=[mx.float32])[0]
s2 = lambda bm: fused_topk_logprobs(bm[None], 64, normalize=False)[1][0, 63:]
print(f'empty {base:.3f} | stage1 {bench(s1)-base:.3f} | stage1+topk {bench(lambda x: s2(s1(x)))-base:.3f} | all {bench(lambda x: FD.draft_logits(head, x))-base:.3f} ms')
