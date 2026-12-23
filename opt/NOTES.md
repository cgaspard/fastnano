# Mistral 5 Nano speed-up work log (M5 Max 128 GB, started 2026-12-22 evening)

Goal: 2x llama.cpp on this Mac for Mistral 5 Nano, both generation and prompt processing, without losing accuracy
(no lower-bit re-quantization). Baselines measured 2026-12-21 with llama-bench f863e43: pp4096 @ub2048 1144 tok/s, tg 59.6 tok/s.
Qwen4 Q8_0 same engine: pp 2114, tg 77.

Provenance: measurements before 2026-12-23 07:00 were taken on a repackaged build of oMLX 0.8.8 whose model-runtime files
(omlx/patches/mistral_large5, omlx/patches/mlx_lm_mtp, scheduler, cli) are byte-identical to the official wheel, with MLX 0.32.5
built for macOS 26 (the PyPI wheel used now is the macOS 27 build).

## Environment
- M5 Max: 18 CPU cores (6 Super + 12 Performance), 40-core GPU, Metal 4, macOS 27.2.1, powermode 2 (High Power).
- GGUF for the llama.cpp baseline: NemoChonk-Nano-95B-A7B-Preview MXFP4_MOE (MXFP4 experts + Q8_0 rest, 2 shards)
- Official checkpoint (mistral format, 59 GB): ~/models/mistral-5-nano/official
- llama.cpp source build: ~/models/mistral-5-nano/src/llama.cpp (f863e43, build/)
- Runtime: oMLX 0.8.8 (MLX 0.32.5), Apache-2.0, with NemoChonk ("Mistral Large 5") support in omlx/patches/mistral_large5;
  official wheel, installed into ~/models/mistral-5-nano/.venv by setup.sh

## Log
- Baseline llama.cpp master 5c9cd37 (Metal, FA on, clean GPU): pp4096 ub512/2048/4096 = 1085/1124/1111 tok/s; pp512 1112; tg128 59.0 (58.4-59.6); tg64@d8192 57.6.
- Hardware probes (hwbench.py, MLX 0.32.5 w/ NAX): GPU streaming read ~500 GB/s; fp16/bf16 GEMM 58-61 TFLOP/s at 2048x3072x9216;
  mxfp4/mxfp8 qmm ~58-60 TFLOP/s, affine-8 ~40; batch-1 GEMV 357-478 GB/s; tiny 40x768x4096 matmul = 0.16 ms (dispatch-bound).
  llama.cpp Metal effective: ~11.5 TFLOP/s prefill, ~315 GB/s decode. => 5x headroom on prefill math, ~1.4x on decode bandwidth.
- Official checkpoint: trunk BF16 (+ qscale_weight fake-quant scales for attention/ffn/shared-expert/indexer tensors, none for GDP),
  experts U8 MXFP4 [4096,384]+[4096,24] scale and [768,2048]+[768,128]. 40 blocks (32 GDP + 8 sparse-attention), 28 MoE + 4 dense FFN, + MTP layer.
  Exact-zero structure in experts: only early layers (layer 5: 18% dead hidden units; later layers <1%) -> lossless compaction not worth it on Nano.
- GGUF tensor types: router gate F32; everything else large Q8_0 (incl. token_embd, output); norms/conv F32.
- convert.py -> ~/models/mistral-5-nano/mlx/nano-q8g64 (52 GB): experts untouched (bytes viewed as uint32), trunk 8-bit affine group 64
  (8.5 bpw = same as Q8_0) with bf16 scale/bias chosen before codes; mean SNR 45.31 dB vs Q8_0 45.25 dB; gate/embeddings/norms bf16.
  Runs in ~45 s with the oMLX python: ~/models/mistral-5-nano/.venv/bin/python convert.py <out>
- FIRST RESULT (bench_omlx.py, oMLX 0.8.8 mistral_large5 runtime, random tokens, no MTP):
  pp4096: chunk 2048 3251 tok/s, chunk 4096 3236-3609, chunk 512 1890-2332  (llama.cpp 1124)  => ~3x
  tg128: 64.8 tok/s @ empty ctx, 62 @ 8k ctx (llama.cpp 59.0 / 57.6) => 1.10x.  NOT yet validated for output equality.
- Validation (val/ref_llamacpp.py + val/cmp_mlx.py; 1504 teacher-forced positions of README prose + Python code, llama.cpp top-40 logprobs):
  llama.cpp batch-path vs its own decode-path: top-1 agree 99.34%, KL mean 6.1e-3, median 1.3e-4 (engine self-noise yardstick)
  MLX nano-q8g64 vs llama.cpp: batch top-1 97.61% KL mean 1.4e-3 median 3.6e-4; decode 97.47% / 1.2e-3; chunk512 97.41% / 1.5e-3;
  PPL 3.9948 / 3.9955 / 3.9973; NLL on ref-top-40 positions: llama.cpp 1.09717 vs MLX 1.0958-1.0964.  => same accuracy.
- oMLX 0.8.8 server (omlx-home/, port 8282, mtp_enabled) end-to-end with bench/bench.py (temp 1.0, min_p 0.005, reasoning low):
  story 76.5/79.8 tok/s, code 88.0/91.5, long 11.7k prompt: prefill 2226/2828 tok/s, decode 98.4/95.9.
  (llama.cpp source build: 59.6 tok/s generation in llama-bench; on the same long prompt prefill 979-1039 tok/s, decode 58.1-58.9;
  bench/clean_src_long_nomtp.json)
  MTP stats: prose accept 49-51% (d1 50%, d2 44%, d3 33%), 1.59 tok/cycle, verify 18.6 ms/cycle, draft 0.54 ms each;
  code 60-62% (d1 63-65%), ~2.0 tok/cycle; after long prompt 72-78%, 2.5-2.7 tok/cycle, 24 ms/cycle.
  Plain decode pass 15.4 ms; each extra verify row ~+3 ms (expert bytes 0.94 GB/row). oMLX already uses exact Leviathan/Chen speculative sampling.
- oMLX no-MTP server: story 63.4 tok/s, long prompt prefill 3040-3208 tok/s, decode 60.9.
- Route overlap (route_overlap.py): adjacent tokens share 32.6% of routed experts (lag 2: 27%, lag 3: 25%); de-duplicating expert reads across
  verify rows would save 16% of expert bytes at 2 rows, 24% at 3, 30% at 4.
- Decode profile, 1 row (profile_decode.py), total 15.95 ms: GDP mixers 5.77 (wqkv_gate 4.22 = 493 GB/s, o_proj 0.60), sparse attention 0.92,
  MoE 4.90 (shared experts 1.90, route 0.57, latent down+up 0.60, routed ~2.1), dense FFN 0.84, wide-residual read/write 1.38, head 2.0-2.1.
  Per-token weight bytes 5.4 GB: GDP wqkv_gate 2.08, experts 0.94, head 0.86, shared experts 0.75, FFN 0.32, attention 0.23, o_proj 0.16,
  latent 0.14, gate 0.09.  Bandwidth floor at 500 GB/s = ~11.3 ms (88 tok/s) => plain decode can't reach 2x; speculation is mandatory.
- MTP head quality (mtp_overlap.py, model's own samples at temp 1): overlap sum(min(p,q)) = 0.51 story / 0.63 code / 0.67 explain; MTP top-1
  agreement 50/61/65%; 4-bit draft head costs <1 point; draft temperature doesn't matter. => oMLX already extracts the head's ceiling.
- Activation sparsity (act_sparsity.py): exactly-zero hidden units after clamped ReLU^2: routed experts 85.7% (76-94% by layer),
  dense FFN 74% (60-84%), shared experts 52% (23-83%). Columns of w2 for those units contribute exactly 0 => exact skip is possible:
  routed w2 0.47 GB/row -> ~0.10, FFN w2 0.16 -> 0.05, shared w2 0.375 -> 0.19 (about -0.7 GB of 5.4 per token, and -40% per verify row).
- Research agents (web, unverified): best published M5 Max exact-precision numbers are oMLX ~74-76 plain / 100-107 with Lightning MTP;
  llama.cpp Metal has only a sequential gated-delta kernel + fixed 32-token MoE tile (why its prefill is 3x slower); upstream MTP on this model
  53 -> 59 tok/s; certified 4-bit screen for the output head saves <=40% of head time; trees need per-branch recurrent state (not worth it);
  block verification +5-8%; nobody has published exact activation-sparsity skipping.
- 2026-12-22 ~19:40 sparse w2 v1 (fastnano/kernels.py: 8 output rows per threadgroup, 4-byte reads per live column): bit-identical to the dense
  kernel but NO speedup (2.15 vs 2.16 ms for 28 layers) -> memory pattern is wrong (strided 4-byte reads); redesign with contiguous column reads.
- Cost model to hit ~118 tok/s: sparse w2 (-13% bytes, -40% per verify row) + fused small ops (-2 ms of 16) + certified head screen (-0.8 ms)
  => plain ~85 tok/s, MTP prose ~105, code ~125.
- 2026-12-22 evening findings:
  * Per token pass = 2962 graph nodes, ~960 real GPU dispatches (298 custom kernels, 200 quantized matmuls, 60 matmuls, ~170 compiled elementwise...).
    Tiny dependent dispatch = ~2 us; CPU graph build 1.1 ms + encode 3.9 ms (overlaps GPU). MLX_MAX_OPS/MB_PER_BUFFER, FAST_SYNCH: no effect.
  * Ablation (ablate.py; marginal cost in the real chain, 1 row, 13.7 ms w/o head): GDP mixers 4.77 (2.24 GB), MoE 4.03 (shared 1.28, route 0.29,
    routed w1+w2 1.57 same-token / 2.28 real tokens), sparse attention 0.58, dense FFN 0.57, wide read/write 0.52, head 2.2, skeleton 0.79.
  * k teacher-forced passes in one eval look 3 ms/pass cheaper, but that is a cache artifact (same small matrices re-read back to back);
    greedy-chained passes show no gain. No hidden per-eval overhead to remove.
  * Achievable GPU bandwidth ~570-600 GB/s (bf16 matvec chain 572; shared experts in chain 586). MLX affine-8 qmv on 60 MB matrices 440-540.
  * Sparse w2 v2 (contiguous 384-B column reads per simdgroup + partials): isolated 1.5x/2.6x faster than dense at 1/4 rows, also with cold caches,
    BUT the naive reduce kernel (each thread reads 320 partial rows strided) costs 2 ms/pass in the chain (latency-bound) -> must restructure.
    In chain without the reduce: -0.6 ms at 1 row, -1.0 ms at 3 rows.
  * Timing noise: Docker Desktop VM + WindowServer cause sporadic +1-2 ms; always interleave A/B rounds and take the best/p25.
  * REJECTED: certified exact head screen (head_screen_exp.py). 4-bit proxy error is 0.15 logits on average but the rigorous bound is 9.4
    (64x slack), so median 44k / mean 94k of 262k rows survive (true min-p set: median 4). Not worth it.
- 2026-12-22 ~19:45 (after context compaction; summary of the last hours):
  * TRUE raw GPU streaming bandwidth (bw.py, minimal kernel, 8 GiB) = 507-523 GB/s; the earlier 570-850 figures were cache/concurrency artifacts.
    Floor for one pass = 5.4 GB / 520 = ~10.3 ms (97 tok/s plain). In the chain the affine-8 qmv and the head kernel run at ~390-400 GB/s.
  * Head kernel variants (head_variants.py: rows per simdgroup 1/2/4/8, threadgroup 128-512): none beats oMLX's reference. MLX_BFS_MAX_WIDTH
    1/4/20/200/1e5: no gain (width 1 slightly worse).
  * Sparse w2 v3 = v2 kernel + STREAMING reduce (lane <-> one partial row read contiguously, simd_sum, 64 output rows per threadgroup):
    in-chain vs stock (chain_variants.py, best of 3): rows=1 -0.46 ms (15.73 -> 15.27), rows=2 -0.77, rows=3 -1.13, rows=4 -1.73 (20.42 -> 18.68).
    nb=4 best for <=4 rows. overlay.py now uses v3. Outputs 99.985% bit-identical per kernel (1 bf16 ULP from fp32 summation order).
  * Launcher: fastnano/serve.py (= `omlx serve` with fastnano/hook.py arming overlay.install after load); serve_bench.sh TAG JSON fast|stock cases.
  * End to end (server, temp 1, min_p 0.005, adaptive MTP): stock story 75.8/81.5, code 90.6/86.8; overlay story 78.1/81.9, code 95.3/88.0 tok/s.
    => only ~+2-3% (sampling variance between runs is of that order; need fixed-seed or many reps).
  * Cycle anatomy from the MTP log (story, 1000 cycles, 1600 tok): backbone 18.34 ms + mtp 0.62 + sample 0.04 + cache 0.08 + other 0.55 = 19.6 ms
    at 1.6 tok/cycle (avg 2.1 rows); raw 2-row pass is 17.0 ms. GPU "Device Utilization" during generation = 74-83%. => ~2.4 ms/cycle of
    loop overhead (verify ops on 262k vocab inside the backbone eval, MTP head eval, python/SSE).
- 2026-12-22 ~20:30-21:05 (second log entry after compaction):
  * REJECTED (measured, no gain): custom affine-8 GEMV for wqkv_gate (stock qmv is already at the in-chain streaming bound); page/line-touch
    prefetch dispatches; sparse min-p verify as a big win (dense verify is only ~0.5 ms; sparse saves ~0.1-0.15 ms/cycle, kept as an option);
    sparse shared-expert/dense-FFN down projection for multi-row passes; fixed depth 3.
  * Dependent GPU dispatches: a kernel that waits on the previous one costs ~10-15 us more than bytes/514 GB/s (60 MB: 135 vs 121 us
    independent; 1 MB: 16-19 us). A pass is ~770 sequential stages -> ~5 ms above the 9.3 ms bandwidth floor. Only shortening the dependent
    chain (fusing stages) can recover it; estimated realistic gain 1.2-1.5 ms/pass.
  * H1 two-stage MAIN head (fastnano/head.py): screen all tokens with the high nibble of the 8-bit head (0.43 GB, own kernel, layout =
    low nibbles cols 0-3 / high nibbles cols 4-7 per uint32, R=2 rows/simdgroup, tg 64), then recompute every token within
    M + 6 logits of the best screening score from the exact 8-bit rows with the stock kernel's arithmetic (M = -ln(min_p)).
    Test (test_head_screen.py, 1368 positions): support mismatches 0, argmax diffs 0, values on the support bit-identical.
    In chain: -1.1 ms at 1 row, -0.69 at 2 rows, -0.64 at 3 rows. Valid only for min-p / greedy sampling without logit processors and
    without logprobs output (tail logits are 4-bit approximations, std 0.185, max seen 1.37).
  * H2 cheap DRAFT head (fastnano/draft.py): 1-bit sign plane (4 amplitude groups per row, 0.1 GB) -> block maxima (64 tokens/block) ->
    top 64 blocks via oMLX's fused top-k kernel -> exact 8-bit rescoring of those 4096 tokens, -inf elsewhere. Any q is a valid
    speculative-sampling proposal. Test (test_draft_head.py, 684 positions): exact top-1 always among the candidates, candidate logits
    bit-identical, overlap with the exact min-p distribution 0.998 (stock 4-bit draft head: 0.964). 0.51 ms vs 0.92 ms.
  * oMLX loop facts: verify pass runs "armed" (qwen35_verify_qmm): compiled per-layer GDP blocks (87 us host replay each, 3.5 ms host build
    per pass), async_eval kick at layer 8, vk split-K kernels for M>=3 (wqkv N=18432). Draft sampler mirrors the target sampler.
    Server loop per cycle: sync -> accept -> draft chain (async) -> rollback -> emit -> build next pass -> sync.
  * NEW TOOLS: loop_bench.py = in-process replica of the server loop (mlx-lm BatchGenerator + Lightning MTP + VLMModelAdapter), matches the
    server (81 tok/s story d1). loop_oracle.py / loop_ab.py = record one generation, then REPLAY it with the host never waiting on the GPU
    (stock function accepts verify_result= and stochastic_result=): same tokens, same shapes -> GPU-bound ms/cycle, low-noise A/B.
  * No-wait replay vs stock loop: only -0.75 ms/cycle at depth 1 (19.06 -> 18.32) and -0.85 at depth 2 (22.57 -> 21.7): the stock loop is
    already ~96% pipelined. Earlier kicks (layers 0,2,4,12,...) recover ~0.4 ms of that.
  * GPU-bound pass (pipelined greedy chain): stock 15.41 / 16.12 / 17.85 / 19.17 ms for 1/2/3/4 rows; overlay 15.0 / 15.39 / 16.71 / 17.86;
    armed path is 0.1-0.5 ms SLOWER than the plain call on this GPU.
  * GPU-bound cycle A/B (loop_ab.py, same trajectory):
      depth 1 story: stock 18.10 | sparse w2 17.36 | +screened head 16.45 | +draft head 15.93 | +sparse verify 15.79 ms  (87.1 -> 99.9 tok/s)
      depth 1 code : 18.25 | 17.67 | 16.56 | 16.13 | 15.98                                              (88.4 -> 100.9)
      depth 2 story: 22.34 | 20.71 | 20.48 | 19.14 | 19.03                                              (79.3 -> 93.1)
      depth 2 code : 22.25 | 20.96 | 20.30 | 19.24 | 19.09                                              (92.5 -> 107.8)
    The second draft costs 3.2 ms per cycle (1.2 ms verify row + 2.0 ms draft step) -> worth it for code, not for prose.
- 2026-12-22 ~21:05-22:10 (third log entry):
  * fastnano/runtime.py = per-cycle wiring around bg._run_verify_cycle_chain: picks the head margin from the request's sampler
    (None = exact head when processors are live, logprobs requested, or sampler not plain min-p/greedy), scopes the draft head, PREBUILDS the
    next verify pass right after the drafts exist (forked caches, adopted at the next cycle if nothing changed), draft-first ordering.
    Env switches: FASTNANO_HEAD / _DRAFT / _PREBUILD / _DRAFT_FIRST / _ROUTER / _MINP / _RUNTIME (all default on), FASTNANO_TIMING=1.
    hook.py installs it after overlay.install; requests with logprobs get a private exact sampler.
  * SEEDED IDENTITY (rt_test.sh, depth 1, N=400, same seed twice): A stock loop story 80.9/81.1 sha 4db54774ccbe, code 89.4 sha 53dc0c8b86ad;
    B prebuild only: same shas, 80.9-81.4 / 89.7-90.1; C prebuild + screened head: SAME shas (token-for-token identical to stock), 86.0 / 94.8;
    D everything (overlay + minp + head + draft head + prebuild): story 93.2-93.4 (sha 52432d6155cd, accept 54.3%, 1.55 tok/cycle),
    code 101.9-102.4 (sha 407dcc1d8ef5, 69.4%, 1.70 tok/cycle); reproducible. Draft-first: same shas, no gain. Depth 2 everything:
    story 90.8-91.1 (1.72 tok/cycle, sha bbd1a39877dc), code 107.2-107.3 (2.04, sha afdea1d3dd4b).
  * Cycle timing (depth 1, all on): 16.36 ms = wait 3.03 + post-sync 0.65 + pass build 3.7 + submit 8.8 + emit 0.19. GPU idle ~0.5-0.6 ms/cycle.
    Depth 2: 3.3 / 1.2 / 4.3 / 9.7 / 0.2. Prebuild alone is only -0.2..-0.3 ms in-process (it hides the server's emit overhead).
  * encode_cost.py: 2-row pass = build 3.38 ms (CPU 2.97) + submit 8.47 (CPU only 4.34: rest is eval throttle = GPU-bound) + tail 3.93 = 15.8.
    Pass graph = 2,304 primitives (Contiguous 572, Reshape 537, CustomKernel 258, Slice 185, QMM 158, Transpose 72, Matmul 48, Conv 25...).
  * Dispatch cost REVISED: ~3-4.4 us fixed per GPU dispatch whether or not it depends on the previous one (fuse_calib.py: router tail
    -4 dispatches x 28 layers = -0.33 ms upper bound; 32 tiny dependent ops = 139.6 us). weave_test.py: interleaving independent chains
    into shared stages with mx.depends gives NO gain -> only fewer kernels helps.
  * ablate.py (2 rows, overlay, stock head, pass ~15.3-15.45 ms): GDP mixers 5.05 (wqkv_gate 3.7 = 1,925 MB at bandwidth; small ops ~1.3),
    sparse attention 0.73, MoE 6.3 (router 0.45-0.55, routed w1+w2 3.35 in-chain vs 2.65 isolated, down/up/norm 0.4, shared 1.87 for 749 MB),
    dense FFN 0.66, head 0.95 screened / 1.5-1.85 stock, residual read/write 0.6. Bandwidth floor 2 rows ~9.4 ms; fully fused ~10.5-11.
  * routed_bench.py (29 switch modules, real inputs): w1 relu2 1.13 ms (1 row) / 1.79 (2 rows, 541 GB/s) bandwidth-bound; sparse w2 0.56 /
    0.84 vs dense stock 1.00 / 1.83. Live routed hidden units 13.5-14.2%.
  * live_frac.py: shared expert live fraction 0.487/row (0.17 layer 3 .. 0.78 layer 25), union 2 rows 0.617, 3 rows 0.690 -> too dense for
    sparse w2. Dense FFN 0.259/row (layers 0: .27, 1: .16, 38: .20, 39: .40), union 2 rows 0.356 -> maybe -0.15 ms; not built yet.
  * SERVER (serve_bench.sh ... fast, 1600 tok, all cycles screened + prebuilt, dropped 0): fixed depth 1 story 91.2 / 91.3, code 98.9 / 98.5;
    fixed depth 2 story 82-87, code 93-106 (noisy); adaptive story 82-87, code 94-98. => depth 1 for prose; oMLX's adaptive sizer picks badly.
  * FUSED ROUTER (fastnano/router.py, overlay switch `router`, FASTNANO_ROUTER=0 to disable): scores + top-10 + renormalised weights in one
    512-thread threadgroup per token instead of 5 dispatches. Bit-identical to stock on 28,999 real rows once the sigmoid is written
    exactly like MLX's (1/(1+precise::exp(|x|)), select) and the weights as (s/sum)*scale with the sum in rank order. test_router.py.
    pass_ab.py: 2 rows 15.11 -> 14.95 ms (-0.16), 3 rows -0.03 (noise). => a removed tiny dispatch is worth ~1.5 us net.
  * Per-layer dispatch counts (layer_ops.py): GDP mixer 12, MoE 14 (5 matmuls, 7 kernels, RMSNorm, Add), ~920 per pass.
  * REJECTED this session: mx.depends weaving; draft-first as a speedup; in-graph predraft; skipping dead w1 units (cannot be certified);
    tree / sibling drafts (+0.12 tok/cycle for +1.0-1.5 ms: no gain); Gumbel coupling (lower acceptance than 1 - TV).
  * State of the goal at 22:10: prompt processing ~3x llama.cpp (done). Generation in-process 93.4 prose / 102-107 code tok/s,
    server 91 / 99-105 (llama.cpp 59.6 -> 1.53x / 1.66-1.77x). Ceiling estimate with all remaining small levers ~105 prose / ~120 code.
- 2026-12-22 ~22:10-23:40 (fourth log entry):
  * EARLY KICK (runtime.py, FASTNANO_KICKS, default "1"): mx.async_eval after layer 1 of every verify pass while the host builds the rest
    (oMLX kicks at layer 8 only). In-process depth 1, same shas: story 93.8-94.7 -> 97.4-98.4, code -> 107.7-108.0. More kicks: no gain / slower.
  * DEPTH POLICY (runtime._Depth, FASTNANO_DEPTH=0 to disable): replaces oMLX's timing-based _DepthController for this model (it parks to
    depth 0 and probes; bad with prebuilt passes). Acceptance EMAs per position, score = expected tokens / COST (1, 1.17, 1.34 per depth),
    deeper only for >3% gain. Interleaved N=1000 x3 (ALT=1f,2f,3a): story fixed-1 96.8, fixed-2 93.7, policy 96.1; code 109.9 / 119.3 / 116.3.
  * SPECULATIVE DRAFT CHAIN (FASTNANO_SPEC=0 to disable): before the cycle's sync, the acceptance packet is built on the GPU and the next
    draft is chained behind it for the outcome "all accepted" (live head cache; undone by trimming + restoring the RNG key with
    mx.random.seed((hi<<32)|lo)). Depth 1 only (hits 55-69%): +1%. At depth 2 the all-accepted outcome is too rare (21-41%).
    Seeded identity unchanged with it (shas below).
  * FUSED GDP MIXER FRONT (fastnano/gdpconv.py, overlay switch gdpconv, FASTNANO_GDPCONV=0): window concat + depthwise conv(4) + SiLU +
    q/k/v/gate splits in one kernel (was ~6 dispatches x 32 layers). Bit-identical on 68,124,672 real outputs (test_gdpconv.py; MLX's conv
    accumulates float32 taps in order, plain or fma both match; sigmoid must be MLX's exact form). pass_ab: -0.10 ms (2 rows), -0.08 (3 rows).
  * SHARED-READ ROUTED W1 (kernels.relu2_mask_dd, overlay switch dedup, default OFF): each distinct expert read once per pass
    (17/27/34% fewer reads at 2/3/4 rows). Bit-identical (test_dedup.py, 119M values) but NOT faster (+0.1 / -0.06 ms): the mxfp4 kernel is
    compute-bound (decode), not read-bound. Rejected.
  * SEEDED IDENTITY with everything on (rt_test.sh D, N=400): depth 1 story sha 52432d6155cd / code 407dcc1d8ef5 (97.7 / 109.8 tok/s),
    depth 2 bbd1a39877dc / afdea1d3dd4b (93.2 / 112.2). Same shas as before the router, kick, spec chain and GDP kernel.
  * GPU-bound replay (loop_ab.py, current overlay): depth 1 cycle 15.46-15.59 ms = pass 14.3-14.6 + draft work 0.6-0.9 + verify ops ~0.1.
    Live loop = 15.5 ms/cycle -> the loop is fully GPU-bound now (no host idle left to remove). Server phases (FASTNANO_TIMING=1):
    wait 2.5 + after-sync 0.83 + pass build 3.14 + submit 9.12 + emit 0.41: the host still waits 2.5 ms per cycle, so the server is
    GPU-bound too.
  * TEMPERATURE does not help the MTP head: prose acceptance stays ~50% at temp 0.7 / 0.3 / greedy (top-1 agreement of the head ~50%);
    code 63-72%. llama.cpp's MTP graph (src/models/nemochonk.cpp) wires the head exactly like oMLX (post-norm hidden in, own post-norm
    output chained), so this is the head's real quality, not an implementation gap.
  * CONFIDENCE DATA (conf_collect.py / conf_analyze*.py, depth 3, 4,083 cycles): q(d1) of the sampled draft predicts acceptance strongly
    (q>=0.95: 0.85-0.93 accepted; q<0.2: 0.28-0.32); previous-cycle outcome and previous confidence predict nothing. Gating depth on the
    draft's own confidence would give +2.0% prose / +5.4% code / +3.5% explain in replay, but the host must wait for the draft before it
    builds the pass (~0.25 ms GPU idle per cycle) -> net ~0 / +3.6% / +1.9%. Not built (complex; code-only gain).
  * SERVER, current build (serve_bench.sh ... fast, adaptive depth, temp 1, min_p 0.005, reasoning low):
      story 96.0 / 94.9 / 99.5 tok/s (llama.cpp 59.6 -> 1.59-1.67x), code 108.7 (one run 99.5 in a slow VM phase; llama.cpp 59.6 -> 1.82x),
      long8k (11,692-token prompt, QA): prefill 3239 / 3216 tok/s (llama.cpp 979-1039 -> 3.2x), decode 119.8 / 118.2 (llama.cpp 58.1-58.9 -> 2.05x).
  * WHY PROSE STOPS AT ~1.65x: a 2-row pass costs ~14.4 ms of which ~10.1 ms is weight reads at the GPU's streaming limit; one more verify row
    costs 1.2-1.5 ms + 0.8 ms per extra draft step, so a row pays only if it is used with probability > ~0.15. Prose: p1 0.5, p1*p2 0.21
    (break-even), siblings 0.13. tokens/cycle is stuck near 1.55 -> even a fully fused pass (~12.5 ms cycle) would give ~115 tok/s.
    Code (p1 0.69, p1*p2 0.41-0.5) pays for depth 2: 119.3 tok/s in-process = 2.0x.
- 2026-12-22 ~23:40-00:25 (fifth log entry):
  * PERSISTENT MULTI-STAGE KERNEL (persist_test.py): one long-lived dispatch walks 8 dependent GEMV stages itself (work items claimed with
    atomics, stage barrier = spin on an atomic counter) vs the same stages as separate dependent dispatches, on the 32 real wqkv_gate
    matrices: mx.quantized_matmul chain 135.6 us/stage, own kernel as 32 dispatches 126.0, persistent 128.4 (best at 160-320 threadgroups
    of 64; 40 or 1280 threadgroups are 2-3x slower). => no gain: the time between big dependent stages is not dispatch latency, so a
    hand-written engine with one dispatch per layer/pass would not recover it. Also: plain stores made by one threadgroup are NOT reliably
    visible to another threadgroup inside the same dispatch (stage 1+ read stale inputs; the atomic counters were right). Rejected.
  * SHARED-READ ROUTED W1 v3 (pairwise, single-thread lookup, 5 KB threadgroup memory): bit-identical, pass delta -0.04 ms (2 rows) /
    +0.12 (3 rows) = noise. Reading 17-27% fewer expert bytes does not help: with 2+ rows the mxfp4 kernel is limited by decode compute.
    Rejected for good (overlay switch dedup stays off).
  * ACCURACY OF THE FAST PATH (val/cmp_fast.py, 1,536 teacher-forced tokens through the same 2/3-row verify passes generation uses):
      vs llama.cpp reference (1,504 positions, top-40 logprobs):  stock verify path top-1 97.34% KL 1.29e-3 PPL 3.9994 | stock 1-row decode
      97.47% / 1.18e-3 / 3.9955 | fastnano all on 97.21% / 1.37e-3 / 4.0022   (llama.cpp batch vs its own decode path: 99.34% / 6.1e-3)
      stock vs stock, other row grouping (3/2 instead of 2/3): same top-1 97.98%, KL of the sampling distribution 9.97e-4, max |dlogp| 1.97
      stock verify vs stock 1-row decode: 97.98%, KL 1.02e-3
      stock vs fused router + GDP front: IDENTICAL (0 of 23,273 support logprobs differ)
      stock vs screened head: identical top-1 and min-p support at every position, sampling-distribution KL 2e-20
      stock vs sparse expert down-projection: same top-1 98.50%, KL 9.68e-4 (float32 summation order -> 1 bf16 ULP on 0.015% of outputs)
      stock vs fastnano all on: 98.50%, KL 9.68e-4  => the whole difference is the down-projection's summation order, and it is the same
      size as the stock engine's own difference between two row groupings. Same weights, same math, same accuracy.
- 2026-12-23 ~00:00-01:30 (sixth log entry):
  * FASTNANO_FIXDEPTH=n added (runtime._Depth pins the depth; benchmarks only). Server code case: fixed 2 = 116.5 / 108.2, fixed 1 = 102.7,
    adaptive hit a slow VM phase (prefill 266 instead of 425 tok/s). The server policy is not broken; runs here differ by +-5% from
    sampling (acceptance 61-74% between repetitions of the same prompt) and VM noise.
  * GPU THREAD MODEL (one-off latency probe, not kept): one GPU thread runs a dependent fma chain at ~13 ns/op; ~32-56k threads run concurrently at
    that speed; beyond that throughput saturates. A kernel whose threads each do >500 serial ops is latency-bound (router: top-10 rounds).
  * Inventory (bytes read per 2-row pass): GDP mixers 2,109 MB, attention 247, MoE 2,047 (routed 20 x 1.91 MB/layer, shared 26.7), dense FFN
    321, screened head ~125+430 -> ~4.85 GB = 9.3 ms at 520 GB/s. The other ~5 ms of the pass = ~870 dispatches x ~3 us + kernels that are
    not at bandwidth.
  * insitu.py (each op replaced by its recorded output, dependencies kept): wqkv 3.89 ms (floor 3.70), routed w1 2.58, sparse w2 1.68,
    reduce 1.05, shared w2 0.74, shared w1 0.43, o_proj 0.43, recurrence 0.41 ... the routed numbers are inflated (replacing an output by a
    constant also removes a memory barrier, so the next kernel overlaps); totals per sublayer from ablate.py stay the reference.
  * seq_bench.py (routed kernels, strictly sequential, real inputs of one pass; us per layer at 2 / 3 rows):
      w1 65.6 / 87.1 (bandwidth floor 64 / 96; compute alone 43 / 61), sparse w2 28.7 / 36.2, reduce 6.8 / 9.0, chain 103.5 / 134.7.
      Sparse kernel = ~4 dispatch + ~8 compute + ~2 scales + ~15 random column reads (300 GB/s effective); group size nb=4 is the best
      (nb=2 +0.28 ms/pass, nb=8 +0.18 in the real pass).
    REJECTED there: table-lookup MXFP4 decode (bit-identical; sparse 27.8 vs 28.7 us, w1 73.8 vs 65.9: constant-array loads cost more
    than the bit trick), float32-subnormal decode (not exact), pair sharing with ONE decode for both tokens (74.8 / 87.1 vs 65.9 / 87.2).
    => the routed path is within ~20 us/layer of its floor (w1 at bandwidth); nothing cheap left there.
- 2026-12-23 ~00:25-02:00 (seventh log entry): the GPU work between two passes (verify step + draft chain)
  * WHERE: per depth-1 cycle the GPU runs pass -> verify (~95 tiny dependent ops) -> draft chain -> next pass, all serial. Measuring rules
    learned: (1) an idle-GPU mx.eval carries a fixed 130-155 us round trip, so marginal latencies need chained copies (verify_lat.py);
    (2) a serial-chain microbenchmark of a small weight set (< ~100 MB touched per iteration) is partly served from cache and looks faster
    than in the loop (MTP eagle_linear: 20 MB in 26 us = 770 GB/s there); (3) a test dependency built as `x + 0 * prev_logit` turns x into
    NaN when the logit is -inf (then the refine runs on every block: 2.2 ms) - use `(prev > 0) * 0`; (4) mx.async_eval of the pass blocks
    ~8.8 ms on MLX back-pressure, so the loop is GPU-bound and the host is not; (5) `half` is a reserved word in Metal.
  * ROUTER rank loop: 12.4-14.3 us/call sequential vs 3.4-4.7 for a trivial kernel; a 2-thread/float4 variant is <= 1 us better. Closed.
  * COUNTING TOP-64 (fastnano/topk.py, FASTNANO_TOPK=0 to disable): block maxima -> a block is out if 64 group maxima beat it -> rank by
    counting -> tokens of the 64 best blocks ranked by counting. Bit-identical to omlx fused_topk_logprobs(lp, 64) incl. tie order on 1,800
    real head rows (all with ties), 240 draft calls, 120 adversarial calls (test_topk.py). 18.2 us vs 115.3 (1 row), 24.7 vs 116.3 (2 rows),
    block threshold 11.4 vs 82.8. Real loop: +1-2% (same shas).
  * COMPILED VERIFY + DRAFT DRAW (minp._compiled, FASTNANO_COMPILE=0): mx.compile with the random state as input/output; same primitives in
    the same order, same random numbers -> same shas. Verify 188 -> 110 us, draw 127 -> 58 us marginal; in the loop within noise at the time
    (the host gap hid it).
  * EITHER-OUTCOME DRAFT CHAIN (runtime._chain_both, FASTNANO_UNIFIED=0): at depth 1 both MTP entries are always folded, the first token is
    chosen in-graph from the packet (draft or its replacement), the draft is read from entry `accepted`; the host only sets the cache offset
    after the sync. Removes a ~415 us GPU-idle gap on every rejected draft. Cycle 15.35 -> 15.11 ms (story), 15.3 -> 15.08 (code). Draft-side
    change (new shas at depth 1: story 29c8da06257e, code 9ada9a3a54cc; old ones reproduce with the switch off). test_unified_chain.py: 152
    adopted rejected-draft chains vs the loop's own one-entry chain on a cloned cache: same top token 152/152, TV mean 0.00066, max 0.0057
    (a 2-entry fold rounds differently from a 1-entry fold; row 0 is causal: test_unified_rows.py).
  * ACCEPTANCE SIMULATOR (capture_pairs.py -> val/pairs.npz: 2,610 depth-1 cycles with the MTP output hidden, the draft q used and the
    target's min-p distribution; eval_accept.py scores any screen offline by sum min(p, q)):
      exact draft head 60.15% (story 52.6, code 71.8, explain 57.6) | current sign screen + 64 blocks 59.99% | sign + exact top-16 dims 60.16%
      => the screen costs 0.16 points; the earlier "96% overlap with the exact head" was mass the target does not want anyway.
      Fixed-column prefix planes as a first stage: half the plane + exact-16 residual, keep blocks within 1.0 of its 64th best (mean 195,
      max 670), full sign on those -> 59.94%; a third of the plane -> 59.3-59.8%. Not built (see host gap below).
    eval_qshape.py / eval_adaptive.py: sharpening q (exponent 0.7-1.5), a tighter draft min-p, or an exponent chosen by confidence bin gain
    nothing on held-out pairs (+-0.1); an oracle exponent per query would give +4 points. The draft is calibrated (acceptance 26% / 38% /
    47% / 57% / 74% / 92% for q_top1 < .3 / .5 / .7 / .9 / .99 / >= .99); what it lacks is information. REJECTED: reshaping q.
  * MAIN-HEAD 1-BIT PRE-SCREEN (eval_head_prescreen.py, 684 real head inputs): sign-score error on support tokens std 2.0, max 15.5 logits;
    needed margin up to 10.2 in 684 queries; at margin 12 a mean of 910 blocks pass, at 16 2,400, at 20 3,750 of 4,096. No safe margin
    saves reads. REJECTED (the nibble screen stays: error std 0.18 vs margin 6).
  * MTP BLOCK = 119 MB per fold (mtp_bytes.py: eagle 20, qkv 15, o 13.4, shared 26.7, routed 10 x 3.34, gate 3.2, down/up 5, indexer 2.5)
    -> bandwidth-bound like everything else. mtp_stages.py (serial chain, partly cache-served): eagle 26 us, attention 73, MoE 181.
  * ROW-SELECTED FOLD (fastnano/mtpfold.py, FASTNANO_ROWFOLD=0): both entries enter the attention, only the entry the draft is read from goes
    through the MoE and the final norm. 347 -> 308 us; bit-identical to oMLX's forward in 41 of 48, max |diff| 0.09 (rounding).
  * REFINE SPLIT (draft.PARTS = 8): the 64 rows of a selected block spread over 8 simdgroups: 83 -> 31 us, logits identical bit for bit
    (test_refine_split.py, 252 states).
  * POPCOUNT SIGN SCREEN (draft._XPLANES + _SIGN_BLOCKMAX_POP, FASTNANO_POP=0): the float kernel was ALU-bound (301 us for 101 MB; a read-only
    kernel 225). x in offset binary (11 bits, step 0.125, range -128..127.9; |x| peaks at 136, median 1.2): sum(x[bit]) = step *
    (sum_b 2^b popcount(w & U_b) - 1024 * popcount(w)), 12 popcounts per 32 weights -> 217 us (the floor). Sign-magnitude planes (2 x NP
    popcounts) are ALU-bound again from 9 bits (245 -> 328 us at 9 -> 12). Same 64 blocks in 63.1 of 64 on average, acceptance on the
    pairs 59.998% vs 59.996% (test_pop_screen.py). A sign-flip float variant was slower (423 us).
  * COMPACT DRAW (draft.top_candidates / draft.draw, FASTNANO_COMPACT=0): exact rows of the 64 selected blocks into a 64x64 table, rank
    by counting, draw; no dense vocabulary vector, no log-softmax over it, no second top-64 search. Same candidates in the same order on
    503 states, max |d log q| 9.5e-7 (test_compact_draw.py). Draft head + draw 382 -> 298 us (478+ before today's changes).
  * LOOP with pop + row fold + compact (depth 1, N=400): SAME shas as before them (29c8da06257e / 9ada9a3a54cc); story 102.1-102.2 ->
    102.7-102.8, code 111.7-112.0 -> 112.9-113.5. Less than the ~200 us of GPU time removed because the HOST is now the limit:
    host_gap.py: sync -> first kick of the next pass = 470-480 us after an accepted draft, 600-620 us after a rejected one (cache rollback),
    while the chain now needs ~606 us (fold 308 + head/draw 298). post_profile.py (per cycle): oMLX's cycle after the sync ~250 us
    (rollback_speculative_cache ~95, context-copy proposal ~38, chain adoption ~19, getattr_static ~23), _settled_verify 40-58.
    Kick position (FASTNANO_KICKS=0 / 0,1 / 1): no difference beyond noise.
  * NOISE SOURCE: corespotlightd bursts (338% CPU at 01:54) cut every number by ~12% (prefill 285-297 instead of 390-420 tok/s); same
    tell-tale as the busy VM phases.
- 2026-12-23 ~02:00-03:30 (eighth log entry): deeper cycles, depth policy, server validation
  * IDENTITY after the seventh entry's changes (seeded, N=400): depth 2 with FASTNANO_POP=0 and the new chain paths off -> banked shas
    bbd1a39877dc / afdea1d3dd4b; depth 1 with FASTNANO_UNIFIED=0 -> 52432d6155cd / 407dcc1d8ef5 with the popcount screen on or off.
  * COMPACT DRAW + ROW FOLD IN THE LOOP'S OWN CHAIN (cycles with 2+ drafts): draft._project_mtp_draft_logits, when called inside the draft
    scope, hands the 64 candidates to the minp._sample_draft_sparse call that follows (thread-local, taken once, dropped on scope exit);
    the dense logits it returns stay a lazy scatter nobody evaluates. mtpfold._mtp_forward gives the fold of the committed tokens
    (logits_keep=1, n >= 2) the last row only. Depth 2 in-process: code 115.4 -> 117.2-118.1, story 97.8 -> 98.2-98.9; same shas with POP=0.
  * EITHER-OUTCOME CHAIN WITH SEVERAL DRAFTS IN FLIGHT (runtime._chain_both(k) + _chain_deeper, FASTNANO_UNIFIED_DEEP=0 to disable):
    k + 1 entries are folded behind the acceptance packet (entry j = draft j if it stood, else the token drawn in its place; entry k = the
    bonus token), the draft is read from entry m = number accepted, and after the sync the host sets the head cache offset to m + 1 and
    chains steps 2..depth as the loop does. Before: host_gap2.py at depth 2: sync -> first draft step built 240-260 us, chain call
    returned 740-800 us, first kick of the next pass 1,140-1,310 us (GPU idle meanwhile).
    test_unified_deep.py (every adoption recomputed with the loop's own fold on a cloned cache; story + code, 402 adoptions): offsets and
    draft counts right in all; proposals equal up to fp16 shape noise (all accepted: TV mean 4e-5; a rejected draft, where 3 entries are
    folded instead of 1-2: TV mean 2-4e-3, max 0.09; second step: TV mean 3-8e-3, max 0.2). Acceptance can move by at most 2 x TV.
    rt_ab.py (new: one process, configurations alternate generation by generation): depth 2 17.56 -> 17.16 ms/cycle (-2.3%).
    Seeded depth 2 (N=400): story 98.9-99.2 -> 104.8-105.5 tok/s, code 116.0-116.9 -> 124.5-124.7 (new shas 8f7d64d66e28 / 7cc8d505be3b:
    draft side only).
  * DEPTH COSTS re-measured interleaved (rt_ab.py, N=400): depth 1 / 2 / 3 = 15.01 / 17.21 / 19.57 ms per cycle. tok/s at depth 1 / 2 /
    3 / adaptive: story 101.2 / 101.7 / 94.3 / 103.0, code 111.6 / 124.0 / 121.5 / 119.9, explain 104.4 / 112.1 / 107.1 / 112.8.
    sim_depth.py replays 9 recorded depth-3 traces (val/conf_d3.npz, 6,352 cycles; P(accepted > j): story .50/.19/.07, code .68/.41/.26,
    explain .63/.34/.18): fixed 1 / 2 / 3 = 106.9 / 111.6 / 106.9 tok/s on average, every variant of runtime._Depth 112.0-112.6, best
    fixed depth per prompt 112.1, hindsight-best depth per 25-cycle window 114.5. => the depth policy is worth <= 0.5%. _Depth.COST set
    to the measured (1.147, 1.304), DEEPER 1.0 (no hysteresis), and no state carried between requests.
  * CONFIDENCE GATING re-examined with the new chain: the pass width can be decided after reading the first draft's q without idling the
    GPU only if the second chain step is always built, so gating saves the third row but not the step: +0.5% code, ~+2% prose over
    depth 1 in the cost model, which the adaptive policy already gets. Not built.
  * SERVER: seeded requests now repeat (srv_seed.py: same seed twice -> same text, another seed differs; the depth policy used to carry
    its acceptance estimate across requests). srv_robust.py (21 request kinds: greedy, temperature, top_p, top_k, min_p, repetition
    penalty, stop sequence, logprobs, max_tokens 1-5, seed, JSON mode, 3 concurrent, streaming): all complete, nothing in the log; the
    fast path engages for min-p samplers and stands down for the others (exact head for top_p / top_k, stock loop with processors).
    val/cmp_fast.py rerun: unchanged (fastnano 97.21% top-1 / KL 1.37e-3 / PPL 4.0022 vs llama.cpp; stock oMLX 97.34% / 1.29e-3 / 3.9994).
  * SERVER NUMBERS, current build, adaptive depth (serve_bench.sh ... fast; clean phases = long8k prefill >= 3,100 tok/s):
      long8k: prefill 3,218 / 3,167 tok/s, decode 124.5 / 121.9 tok/s          (llama.cpp 979-1,039 and 58.1-58.9 -> 3.2x and 2.1x)
      story:  100.1 / 97.6 / 102.1 / 100.9 tok/s                               (llama.cpp 59.6 -> 1.64-1.71x)
      code:   116.6 / 113.4 / 120.2 / 116.7 tok/s                              (llama.cpp 59.6 -> 1.90-2.02x)
    In-process, N=1600, adaptive: code 122.2, story 102.4. Server per-cycle host phases (FASTNANO_TIMING=1): verify build+wait 1.9,
    after sync 0.5, pass build 3.0, pass submit 9.1 (blocked on the GPU), emit 0.4 ms -> the server adds nothing measurable.
    Slow phases seen tonight (runs discarded): 03:00 (VM at 150% CPU) and 03:14-03:18 (softwareupdated had just started): story 66-86,
    code 90-100, long8k prefill 1,875-2,650.
  * WHERE THE TIME GOES NOW: depth-1 cycle 15.0 ms = 2-row pass ~14.3 (4.85 GB of weight reads = 9.3 ms at 520 GB/s, the rest ~870
    dispatches and kernels below bandwidth) + verify 0.1 + draft step ~0.5-0.6. A third row costs ~1.6 ms, a second draft step ~0.6 ms.
    The GPU no longer idles at depth 2; at depth 1 it idles ~0.1 ms per cycle on the host.
  * LEFT, each <= 1% (not built): two-stage draft screen (half plane + exact top-16 dims needs a column-major copy of the head and its
    scales: -85 us per draft step), lower-bit copies of the MTP block's dense weights for drafting (-70 us per step, acceptance to be
    measured), host path after the sync (-0.1 ms), 3-bit main-head screen (-0.15 ms if the kernel stays at bandwidth), more backbone
    fusions (1.5 us per removed dispatch). A static or adaptive "hot vocabulary" for the draft screen (-150 us per step) trades
    content-dependent acceptance for speed. None changes the picture: prose is limited by tokens per pass (1.5-1.6), not by engine overhead.
  * CHECKED AND DROPPED (03:35-04:05), all with rt_ab.py on identical trajectories:
      - thread QoS of the generation thread (user-interactive / user-initiated / default): 15.06-15.08 ms per cycle in all three.
      - Python GC (off, frozen heap, threshold 20,000): 14.94-15.00 vs 14.98 ms: noise.
      - head screen at 3-4 rows (time_head_rows.py): a serial microbenchmark shows the screen at its bandwidth floor for 1-2 rows (871 us
        for 453 MB) and above it for 3 rows (1,070 us; 900-990 with 3 weight rows per simdgroup), but in the loop at depth 2 the old and
        the new kernel give the same cycle (16.94 / 16.95 / 16.94 ms). ALU-bound kernels run slower in a bursty microbenchmark than in the
        saturated loop (GPU clocking), so such numbers must be confirmed in the loop. head.py left as it was.
        Refine: 83-199 tokens recomputed per row on average (median 8-34, max ~2,500), 40-55 us.
  * SERVER WITH THE PREFIX CACHE ON (--paged-ssd-cache-dir + --hot-cache-max-size 8GB; srv_cache.py, 3-turn conversation over the 11.7k
    prompt): turn 2 and 3 reuse 11,684 / 11,740 cached tokens (first token after 0.24-0.35 s instead of ~3.7 s), decode 118-131 tok/s,
    answers correct. Launcher ~/models/mistral-5-nano/serve-fast.sh (cache on): story 99.6 / 99.5, code 123.8 / 114.9, long8k prefill
    2,731 / 2,726, decode 130.2 / 119.0. CORRECTION 04:30: that prefill figure was a slow phase, not the cache: srv_prefill_probe.sh
    (4 cold 11.7k prompts each way): cache on 3,213 / 3,161 / 3,224 / 3,202 tok/s, cache off 3,236 / 3,231 / 3,121 / 2,986. The prefix
    cache costs nothing measurable on a cold prompt (its own phase timers add up to ~3 ms per request).
  * TWO-STAGE DRAFT SCREEN WITHOUT EXACT DIMS (eval_accept2.py on val/pairs.npz; a static prefix of the sign plane = the columns with the
    largest typical |x| keeps K1 blocks, the full sign score ranks those, top 64 refined): acceptance 59.99% now; half the plane keeping
    256 / 512 / 1024 blocks -> 59.62 / 59.86 / 59.99%; a third of the plane keeping 512 -> 59.27%; a sixth -> 55.0%. So at best ~60 us of
    reads saved per draft step (0.4% of a cycle) for -0.13 points of acceptance (-0.2%). DROPPED.
  * BLOCK VERIFICATION (Sun et al., ICLR 2025: accept the longest prefix with the joint ratio, exact for any proposal) simulated on
    recorded depth-3 cycles with the full target supports and proposals (blockv_collect.py -> val/blockv_d3.npz, 1,696 cycles;
    blockv_sim.py computes the exact expectation over the acceptance coins): accepted drafts per cycle, token rule -> block rule:
      depth 2: story 0.715 -> 0.726 (+0.6% tokens/cycle), code 1.038 -> 1.043 (+0.3%), explain 0.946 -> 0.953 (+0.4%)
      depth 3: story 0.799 -> 0.827 (+1.6%), code 1.256 -> 1.278 (+1.0%), explain 1.115 -> 1.130 (+0.7%); depth 1: identical by definition.
    The head's rejections are mostly hard ones (the target gives the drafted token ~no mass), which a joint test cannot rescue.
    Worth <= 0.6% at the depths that pay. DROPPED.
  * SAMPLER SETTINGS on the server (serve-fast.sh, 1,000 tokens, two runs each; tok/s):
      story: temp 1.0 / min_p 0.005: 99.7 / 100.5 | temp 0.7: 96.2 / 91.9 | temp 0.3: 102.1 / 95.7 | greedy: 95.5 / 96.9 |
             min_p 0.05: 89.3 / 96.5 | top_p 0.95 (stock oMLX sampling path, exact head): 88.2 / 89.9
      code:  107.1 / 115.6 | 120.9 / 111.7 | 110.0 / 115.6 | greedy 110.0 / 114.6 | min_p 0.05 113.6 / 110.1 | top_p 0.95 104.3 / 102.6
    => every sampler setting is served; min-p and greedy get the full fast path, the others ~10% less.
- 2026-12-23 ~04:05-04:35 (ninth log entry): prompt processing
  * ablate_prefill.py (one component removed at a time, 2048-token chunks of the real 11.7k prompt, in-process; noisy, +-10%): a chunk
    costs ~644 ms; MoE 46% (routed experts ~32% = ~209 ms, of which 92 ms is the bandwidth floor of reading all 512 experts of all 28
    layers once per chunk = 48 GB), wqkv_gate 17% (7.4 TFLOP in 112 ms = 66 TFLOP/s: at the GEMM peak already).
  * CHUNK SIZE (prefill_chunks.py, in-process, interleaved; tok/s): 1024: 2,318 | 2048: 2,584 | 3072: 2,625 | 4096: 2,897 | 6144: 2,960 |
    8192: 2,834 | one chunk of 11,692: 2,914; peak memory 84.8 / 87.4 / 90.1 / 92.9 GB at 2048 / 4096 / 6144 / 8192.
    (The in-process harness is ~20% slower than the server at prompt processing: the scheduler arms more prefill patches.)
  * hook._arm_prefill_step: FASTNANO_PREFILL_STEP=n sets SchedulerConfig.prefill_step_size (oMLX default 2048, no CLI flag; the paged
    prefix cache takes the same value as its block size). Server, cold 11.7k prompt (srv_prefill_probe.sh, first token timing):
      2048: 3,216 / 3,198 / 3,228 / 3,225 | 4096: 3,115 (first use of a new chunk shape) / 3,456 / 3,394 / 3,392 | 6144: 2,694 (first) /
      3,552 / 3,506 / 3,286.
    Long cold prompts (srv_long.py; 4096 vs 2048, same noisy phase): 58k tokens 3,047 vs 2,748 tok/s, 116k tokens 2,870 vs 2,608;
    answers after them at 105-123 tok/s and correct; server footprint 79-82 GB, peak 95 GB.
    => serve-fast.sh now exports FASTNANO_PREFILL_STEP=4096 (+6-11% on long cold prompts). Cost: prefix-cache snapshots every 4096
    tokens, so the FIRST request that branches inside a cached prompt reuses up to 2,048 tokens less (srv_branch.py: same document,
    new question -> 8,192 of 11,686 reused, first token after 1.2 s; the scheduler then stores a snapshot at the branch point, and the
    next question reuses 11,669, first token after 0.22 s). srv_cache.py, srv_robust.py, srv_seed.py pass with the new default.
  * For reference: llama.cpp (source build, ubatch 2048) processes this model's prompts at ~1,000-1,140 tok/s at 4-12k tokens
    (llama-bench pp4096 1,144; 979-1,039 on the 11.7k prompt through llama-server); longer prompts were not run on the source build.
- 2026-12-23 ~04:40-06:20 (tenth log entry): outputs that copy from the context; pass cost by rows; three dead ends
  * Left over from the ninth entry: GPU device utilization while a 58k-token prompt is processed: median 99%, mean 98.4% (prompt
    processing is GPU-bound). Wide residual: oMLX already fuses read+norm and write (4 skeleton dispatches per layer); fusing
    write+read would save <= 71 dispatches ~ 0.1 ms per pass (<= 0.7%): not built. Cycles whose min-p support is wider than the 64
    candidates (dense redraw on the host): story 6-8% of depth-3 cycles, code < 0.5%: worth <= 0.5% on prose: not built.
  * THE LOOP ALREADY DRAFTS FROM THE CONTEXT (prompt lookup): patches/mlx_lm_mtp/context_copy.py, wired in bg._context_copy_drafts.
    3-gram index over prompt + output, longest backward match (<= 64) among the 32 latest occurrences; a copy needs a 12-token match
    and proposes 7 tokens (8-row verify pass), or 15 (16 rows) when the target "verifies 16-row windows", the previous copy was accepted
    whole and the match is >= 64 tokens; 4 first-token misses in a row pause copies for 8 cycles. A copied draft has q = 1 on its token:
    accepted with probability p(token), so the output distribution is untouched. For this model the window was the narrow one (no
    declared _omlx_mtp_max_verify_rows and not "row exact").
  * PASS COST BY ROWS (rows_cost.py, pipelined passes, ms): rows            2      3      4      6      8     16
        overlay + screened head (was the state)                         14.58  15.49  16.56  22.47  29.10  28.10 (head not eligible)
        overlay + stock head                                            15.87  16.31  17.04  19.16  21.72  28.65
        stock kernels + stock head                                      16.40  18.39  20.40  23.95  27.70  37.16
    The head screen is ALU-bound from 5 rows on, so the 8-row copy passes ran SLOWER with my head than without it.
    -> head.MAX_ROWS = 4 (FASTNANO_HEAD_ROWS): 2: 14.20 | 4: 16.49 | 5: 18.22 | 6: 19.37 | 8: 21.56 | 16: 28.43 (~1.2 ms per extra row).
    rt_ab.py, interleaved, same trajectories (noisy phase): edit_file 129.8 -> 150.7 tok/s, extract 150.2 -> 163.5.
  * 16-ROW COPY WINDOWS. The loop's rule: a declared cap decides, else only row-exact targets get 16 rows. This model: compiled verify
    blocks cover B*L <= 16; GDP rollback reads per-row snapshots up to 8 rows and REPLAYS the recurrence for the accepted prefix beyond
    (language.rollback_speculative_cache); KV leaves are trimmed. Checks:
      - test_wide_rollback.py: two passes that share the accepted prefix and differ in the rejected tail, rolled back, then the same
        probe pass: logits bit-identical in 36 (8-row) + 60 (16-row) cases -> nothing of a rejected row survives. State after a rollback
        vs the same tokens fed without one: mean TV of the probe distribution 0.0226 (max 0.10), against 0.0163 (max 0.08) between
        two rollback-free ways of feeding them (one pass / single rows / two passes); with oMLX's stock kernels 0.0217 vs 0.0169.
        That spread is pass-shape rounding amplified by the top-10 expert routing, it exists without any rollback and without my kernels.
      - test_loop_consistency.py: every distribution the loop verified a token against, recomputed by a teacher-forced pass over the
        final text: mean TV 0.0027-0.0033 with 8- or 16-row windows alike, same top-1 in 99.6-99.8% of rows; bookkeeping errors 0.
        FORCE=0.35 (deliberately poor 15-token drafts): 82 partly accepted wide windows, the first row after them mean TV 0.009-0.013,
        the same as after a partly accepted MTP cycle (0.011-0.013).
    Live A/B (rt_ab.py, sampled, 3 seeds, interleaved; tok/s; w0 = 8-row windows, m16 = wide after a 16-token verbatim run instead of 64):
        edit_file 213.7 -> 258.2 (w16) -> 256.2 (w16m16) | extract 177.0 -> 187.5 -> 195.3 | quote_qa 127.2 -> 127.6 -> 122.5 |
        refactor 123.6 -> 123.7 -> 124.2 | config_edit 151.0 -> 150.2 -> 148.4 | ALL 158.5 -> 169.4 -> 169.3
    -> runtime.install declares _omlx_mtp_max_verify_rows = 16 (FASTNANO_COPY_ROWS, 0/8 = the loop's 8 rows) and _cycle lowers the
    copier's wide match to 16 (FASTNANO_COPY_WIDE_MATCH; replay below: extract +4.6%, nothing else moves; it is what the loop itself
    uses for drafters that set wide_after_one_window).
  * COPY POLICY ANALYSIS. copy_rec.py records runs cycle by cycle; copy_policy.py: because a copied draft is deterministic, the number of
    tokens ANY copy would have had accepted at an anchor is known exactly from the tokens that followed, so MTP cycles (what they really
    yielded) can be compared with would-be copies by match length (18 runs, 9 kinds of prompt, 10.5k cycles; tok/s, MTP vs best copy):
        match 3-4: 134-138 vs ~100 | 5: 138 vs 124 | 6-7: 146 vs 141 | 8-11: 136 vs 181-185 (copy wins; the loop waits for 12) |
        but per prompt: 5-7-token matches pay in a file being rewritten (134 -> 209-239) and lose in config-like text (173 -> ~105);
        "transformed copy" text loses even at 12-15 tokens (93 vs ~135).
    copy_sim2.py replays the recorded runs under a policy (exact for copies, recorded yields for MTP cycles; it reproduces the recorded
    rates within 1-5%). TOTAL tok/s: 8-row windows 135.8 | 16-row 138.2 | + wide after 16 tokens 138.7 | + enter at 8 tokens 139.0 |
    adaptive controller 139.6. The adaptive controller (fastnano/copydraft.py: per request and per match-length bucket, running estimates
    of what copies of 3/5/7/15 tokens would have had accepted, scored for every cycle whether or not a copy was proposed) is +0.6% over
    the simple settings, with -1 to -2.5% on two prompts: NOT ENABLED (FASTNANO_COPY_POLICY=adaptive to try it). Even in a file edit
    60% of the time goes to MTP cycles on text that is new, which no copy policy touches.
    LESSON: greedy decoding does NOT give identical text across draft policies (near-tie flips), and one run per policy differs by
    +-20% from the text alone. Compare policies by replay or over several seeds.
  * Copy cycles cost 3-6 ms more than their pass (verify of 8/16 rows, fold of the rows into the MTP head, lookup, build). Not chaining
    MTP drafts behind a copied window (FASTNANO_COPY_SPEC=0) saves 0.2-0.8 ms per 16-row cycle (<= 2%); timing runs only, so the chain
    stays on. Note for timing by cycle type: the host blocks in the NEXT pass's submit, so entry-to-entry durations mostly reflect the
    following pass, not the cycle they are attributed to.
  * DEAD END, "pre-build the next pass while the GPU is busy". pass_gpu_time.py first showed 10.2 ms of GPU time for a 2-row pass
    against 14.0 in the loop. WRONG: inside _call_backbone_impl the verify kernels are armed, and the model code then hands layers 0-8
    to the GPU from within the build (language._verify_gdp, layer 8; my runtime adds layer 1), so a fifth of every pass had run before
    the timer started. With that kick suppressed during the builds: 2 rows 13.91 (loop) vs 12.98 ms (graphs built beforehand; building
    takes 0.90 ms), 4 rows 16.48 vs 15.96, 16 rows 28.29 vs 25.94. The loop is within 3-8% of GPU-bound; not worth a redesign of
    prebuild/adopt. (If it is ever wanted: a token-id array whose buffer is overwritten after the graph was built works - np.asarray of
    an evaluated mx array is a writeable view of the same memory - but the kicks must not fire during the pre-build.)
  * Server (serve-fast.sh, new defaults): srv_robust.py all OK, srv_seed.py repeats (hashes differ from before: the model's reasoning
    quotes the prompt, which makes 8-row copy passes, and those now run the stock head), srv_cache.py OK, 0 errors. srv_copy.py (new):
    file edit 229.7 / 209.8 tok/s, extraction 146.0 / 150.9 through the API. Those and everything after 05:45 were measured in a slow
    phase (WindowServer, Docker VM, coreaudiod busy): the standard story bench went from 99.9 / 99.0 to 78-88 tok/s within ten minutes
    with no change on my side; code 105.4 / 102.4 before it. The "timing[backbone=...]" fields of the server's MTP log line do not add
    up to wall time; do not derive tok/s from them.
  * Seeded identity after all of it (rt_test.sh, N=400): depth 1 story 29c8da06257e, code 9ada9a3a54cc; depth 2 8f7d64d66e28, 7cc8d505be3b.
- 2026-12-23 ~06:20-06:35: final build, checks
  * FASTNANO_COPY_SPEC default is back to 1 (chain MTP drafts behind a copied window, the behaviour all checks ran with).
  * Server on the final code (machine in interactive use, a VM at ~110% CPU, so prompt processing reads low): bench.py x2: story 102.2 /
    102.9 / 100.1 / 95.6 tok/s, code 121.0 / 114.3 / 118.5 / 123.7, answer after the 11.7k prompt 129.1 / 119.3 / 136.0 / 133.7 (prompt
    2.69-2.77k tok/s); srv_copy.py: file edit 276.7 / 250.5, extraction 209.1 / 164.3, quote_qa 124.6 / 116.0, config edit 163.5 / 152.1;
    srv_robust.py 21 OK, srv_seed.py repeats (story c711d43929, code 8228008263), 0 errors in the log.
    (The 105 / 102 tok/s code reading at 05:40 was the bench's own spread plus the slow phase: the bench is unseeded.)
  * rt_test.sh: 29c8da06257e / 9ada9a3a54cc (depth 1), 8f7d64d66e28 / 7cc8d505be3b (depth 2). test_loop_consistency.py, final code,
    SEED=5: edit_file 246.0 tok/s, 0 bookkeeping errors, TV mean 0.0020, same top-1 99.69%; extract 161.9 tok/s, 0 errors, 34 partly
    accepted wide copies, first row after them TV mean 0.0014, all rows 0.0033, same top-1 99.77%.
  * Checked for the record: official params.json says the trunk's native precision is FP8 (quantization.qformat_weight fp8_e4m3, blocks
    of 32, power-of-two scales; README: "trained ... at MXFP8 precision"), experts MXFP4. So there is no lossless trunk format below
    8 bits: the ~4.4 GB of 8-bit trunk reads per pass cannot be halved without real quantization.
  * NOT TRIED, the only ideas left for prose: (1) training the MTP head on the model's own output distribution (exactness kept; the
    head is calibrated already, so the gain is probably a few points of acceptance, and it needs hours of teacher-forced passes plus
    training); (2) lenient acceptance (accept a draft when p/q >= u/l with l > 1): faster, but the output is no longer the model's
    distribution, so not built; (3) removing the ~0.9 ms of GPU idle per cycle between the sync and the first kick (<= 7%, realistically
    2-3%, needs outcome-independent pre-built passes).
- 2026-12-23 ~06:45-07:10: the official oMLX 0.8.8 wheel
  * setup.sh: uv venv (Python 3.11.18) + omlx-0.8.8-cp311-cp311-macosx_15_0_universal2.whl from the v0.8.8 release (sha256 00418ab4...)
    -> omlx 0.8.8, mlx 0.32.5 (macosx_27_0 wheel), mlx-lm 0.32.3.dev8, mlx-vlm 0.8.1; 1.1 GB.
  * Against the repackaged build everything so far ran on: 13 of 782 files of the omlx package differ (server.py, engine_core.py,
    exceptions.py, engine/decision.py, torch_runtime.py, admin/routes.py, one adapter, one compat shim and the five native
    custom-kernel extensions); nothing under omlx/patches/mistral_large5 or omlx/patches/mlx_lm_mtp, nor scheduler.py or cli.py.
    MLX: same version, different build (4 binaries differ). mlx_lm: only the version file.
  * Every overlay module imports and every hooked function exists. rt_test.sh configuration D (everything on), N=400, on the
    official wheel: depth 1 story 29c8da06257e, code 9ada9a3a54cc; depth 2 story 8f7d64d66e28, code 7cc8d505be3b = the same
    token sequences as before.
  * Speed, alternating the two builds while another model engine was loaded on the machine (so both read low): official wheel
    story 87.6-88.6 / code 97.8-100.6 tok/s, repackaged build story 79.9-87.6 / code 90.9-100.3. No difference beyond the noise.
  * serve.py on the official wheel: server up, overlay armed ("context-copy drafts verify 16-row windows"), no errors at start.
  * ./serve-fast.sh from the cleaned tree on the official wheel (07:07, short check): srv_seed.py repeats and gives the same
    hashes as on the repackaged build (story c711d43929, code 8228008263; seed 8 differs), srv_robust.py 21 OK, 0 errors in the log.
    The full server benchmark has not been rerun on the official wheel.
