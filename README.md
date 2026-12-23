# fastnano

A speed overlay for **Mistral 5 Nano** (NemoChonk-Nano-95B-A7B-Preview) on Apple silicon. It runs the model on
[oMLX](https://github.com/jundot/omlx) 0.8.8 and replaces the slow parts of that runtime for this one model, without
changing the weights.

Goal of the work: twice the speed of llama.cpp on the same machine with the same accuracy, so no extra quantization.

## Results

M5 Max (40-core GPU), 128 GB, macOS 27.2.1, AC power, High Power mode. Same model and same weight precision in every
column (routed experts in their native MXFP4, everything else 8-bit). Sampling: temperature 1.0, min_p 0.005.

| Workload | llama.cpp | oMLX 0.8.8 as shipped | oMLX + fastnano | vs llama.cpp |
|---|---|---|---|---|
| Prose, tok/s | 59.6 | 77-80 | 96-103 | 1.7x |
| Code, tok/s | 59.6 | 88-92 | 114-124 | 1.9-2.1x |
| Answer after an 11.7k-token prompt, tok/s | 58.5 | 96-98 | 119-136 | 2.0-2.3x |
| Rewriting a 2k-token file, tok/s | not run (general rate ~59) | not run | 250-277 | about 4x |
| Extraction from the prompt, tok/s | not run (general rate ~59) | not run | 164-209 | about 3x |
| Prompt processing at ~12k tokens, tok/s | ~1,010 | 2,200-2,800 | ~3,400 | ~3x |
| Prompt processing at 116k tokens, tok/s | not run | not run | ~2,900 | |

The llama.cpp column is a source build (commit f863e43, Metal) on the model's MXFP4_MOE GGUF, without llama.cpp's own
MTP drafting, which was slower for prose. Generation is the llama-bench rate, which does not depend on the text. The
11.7k-prompt rows were measured through llama-server with the same benchmark client (`bench/clean_src_long_nomtp.json`);
llama-bench gives 1,144 tok/s for a 4,096-token prompt.

The oMLX and fastnano columns were measured on a repackaged build of oMLX 0.8.8 (same model-runtime files, MLX 0.32.5 built
for macOS 26). On the official wheel that `setup.sh` installs, the overlay reproduces the seeded test outputs token for token,
in process and through the server, and ran at the same speed under the same machine load. The full benchmark has not
been rerun there.

Prose stops at about 1.7x. One verify pass needs 13.0 ms of GPU time and the loop runs it in 13.9 ms, most of it
weight reads at the GPU's memory bandwidth, and the model's draft head gets about half of its guesses accepted on
prose. The model's trunk is trained at 8-bit precision (FP8), so there is no lossless smaller format to read faster.

## Accuracy

- The weights are the ones llama.cpp runs: experts copied byte for byte, the rest 8-bit (8.5 bits per weight, as Q8_0).
- Against a llama.cpp reference over 1,504 teacher-forced positions (`opt/val/cmp_fast.py`): top-1 agreement 97.21%,
  KL 1.37e-3, perplexity 4.0022. Stock oMLX on the same test: 97.34%, 1.29e-3, 3.9994. llama.cpp against its own other
  code path: 99.34%, 6.1e-3.
- Everything done to the draft side (draft head, copied drafts, deeper chains) only changes the proposal. Speculative
  sampling corrects any proposal exactly, so the output distribution is the model's.
- Seeded requests repeat. A rollback after a rejected draft leaves nothing behind: bit-identical logits in 96 cases
  with 8- and 16-row passes (`opt/test_wide_rollback.py`). `opt/test_loop_consistency.py` recomputes every
  distribution the loop verified a token against with a plain forward pass.

## Requirements

- Apple silicon Mac with 128 GB of memory. The server uses about 85 GB, 95 GB at peak while a long prompt is processed.
- macOS 15 or later (the oMLX wheel's minimum). Measured on macOS 27.2.
- Python 3.11 and git. `setup.sh` uses [uv](https://github.com/astral-sh/uv) when it is installed, otherwise
  `python3.11 -m venv` and pip.
- oMLX **0.8.8** exactly. The overlay patches oMLX internals, and `setup.sh` installs the official 0.8.8 wheel with the
  dependency versions it pins (MLX 0.32.5). oMLX 0.8.9 is out; the overlay has only been validated on 0.8.8.
- The scripts assume this repository is at `~/models/mistral-5-nano`.

## Setup and use

1. Clone this repository to `~/models/mistral-5-nano`.
2. Create the environment (`.venv`, about 1.1 GB): `./setup.sh`
3. Put the official model release (`params.json`, `consolidated-*.safetensors`, `tekken.json`) in `official/`.
4. Build the MLX checkpoint (about 45 s, 52 GB): `.venv/bin/python opt/convert.py mlx/nano-q8g64`
5. Start the server: `./serve-fast.sh`. It prints its PID and serves an OpenAI-compatible API at
   `http://127.0.0.1:8282/v1`, model `nano-q8g64`. Stop it with Ctrl-C or by PID.
   On its first start it writes the model's defaults to `opt/omlx-home/model_settings.json` (temperature 1.0, top_p 1.0,
   min_p 0.005, MTP on): oMLX's own defaults leave MTP off and sample with top_p 0.95, and neither uses the fast path.

The fast path covers min-p and greedy sampling without logit processors. Requests with top_p, top_k, a repetition
penalty or a JSON grammar run on oMLX's own path: still correct, slower. Text only. The switches (`FASTNANO_*`) are
listed in the header of `serve-fast.sh`. `FASTNANO_PYTHON=/path/to/python` points the scripts at another Python that has
oMLX 0.8.8 installed.

## How it works

### The problem

One generated token reads about 5.4 GB of weights. The M5 Max GPU streams memory at about 520 GB/s, so one pass of the
model cannot take less than about 10 ms. Stock oMLX needs 15.4 ms, and even a perfect pass would give 97 tok/s, short
of twice llama.cpp's 59.6. Doubling it needs two things: more than one token per pass, and passes that cost less.

### Draft and verify

The model ships with a small draft head (its MTP block, one extra layer) that guesses the next tokens from the last
hidden state. oMLX's generation loop uses it for speculative decoding:

1. The draft head proposes the next one to three tokens.
2. One batched pass of the full model scores the last committed token and the drafts together, one row per token. That
   gives the model's real distribution at every drafted position.
3. Each draft is accepted or replaced by speculative sampling (the accept/reject rule of Leviathan et al. and Chen et
   al.). The rule is exact for any proposal: the output has the model's own distribution however good or bad the drafts
   are. Bad drafts only cost speed.

On prose about half of the first drafts are accepted (about 1.6 tokens per pass), on code about two thirds. fastnano
keeps this loop and its acceptance rule and makes every part of a cycle cheaper.

### What fastnano changes

**1. Routed experts: skip the weights that cannot matter** (`kernels.py`, `overlay.py`). Every MoE layer sends a token
to 10 of 512 experts. After an expert's activation (a clamped squared ReLU) about 86% of its 4,096 hidden units are
exactly zero, and a zero unit adds nothing to the down projection. The kernel computes the up projection together with
a bit mask of the live units, then reads only the live columns from a column-major copy of the MXFP4 weights. This saves
0.5 ms on a 1-row pass and 1.7 ms on a 4-row pass. The only difference from the stock kernel is float32 summation order
(one bfloat16 ULP on 0.015% of outputs).

**2. Fewer GPU dispatches** (`router.py`, `gdpconv.py`). A pass is about 920 GPU dispatches, each with 3 to 4 µs of
fixed cost. The router tail (scores, top-10 selection, renormalised weights: five dispatches in each of the 28 MoE
layers) is one kernel, and so is the front of each of the 32 mixer blocks (window concatenation, depthwise convolution,
SiLU and the q/k/v/gate splits: about six dispatches). Both are bit-identical to the stock path.

**3. Output head: a cheap screen, then exact values where they count** (`head.py`). The output head is 262,144 x 3,072
8-bit weights, 0.86 GB read in full for every row (1.7 ms). A min-p sampler only uses tokens within -ln(min_p) = 5.3
logits of the best one, typically 4 tokens. So the head first scores every token from the high four bits of each weight
(half the bytes, error 0.18 logits standard deviation), then recomputes from the full 8-bit rows every token within
5.3 + 6 logits of the best screened score. All other tokens keep a score far below the cut, so the sampler drops them
exactly as it would have. On 1,368 test positions the surviving tokens and their values were identical to the stock
head's. It saves 1.1 ms on a 1-row pass. It is used only when nothing reads the tail of the distribution (min-p or
greedy sampling, no logit processors, no log-probabilities requested) and for passes of up to 4 rows.

**4. Draft head: score 4,096 tokens, not 262,144** (`draft.py`, `topk.py`, `mtpfold.py`). Because the acceptance rule
is exact for any proposal, the draft does not need the whole vocabulary. A 1-bit plane of the head (0.1 GB against the
stock draft head's 0.43 GB) scores blocks of 64 tokens with popcounts, the 64 best blocks are rescored from the exact
8-bit rows, and every other token is left out of the proposal. This costs 0.16 points of acceptance and takes the draft
head and its draw from about 0.9 ms to 0.3 ms per drafted token. The 64 best candidates are found by counting in three
wide kernels (18 µs against 115 µs, same result including the order of ties), and the draft block only finishes the
entry the draft is read from.

**5. Acceptance test on 64 candidates** (`minp.py`). The stock loop runs about fifty vocabulary-wide array operations
per cycle for the acceptance test, the residual draws and the bonus draw. With min-p the surviving set is tiny (median
4 tokens, 99th percentile 38), so the same arithmetic runs on the top 64 candidates as one compiled graph. When the
64th candidate still passes the min-p cut, the cycle falls back to the stock dense path, so the sampled distribution is
unchanged.

**6. Generation loop: no idle GPU** (`runtime.py`). The stock loop waits for a pass, decides which drafts stand, drafts
again and only then builds the next pass. fastnano hands the first layers of the next pass to the GPU while the host
builds the rest (oMLX starts at layer 8), and prepares that pass on forked caches before the tokens of the current one are emitted. The next
drafts are chained on the GPU behind the acceptance test for every possible outcome, so they exist before the host
knows which drafts stood (this removes about 0.4 ms of idle GPU after every rejected draft). The number of drafts per
cycle follows the measured acceptance: a second draft costs about 3 ms and pays for code, not for prose.

**7. Copied drafts** (`runtime.py`). When the output repeats text from the prompt or from earlier output (file edits,
quotes, extraction), oMLX drafts by copying instead of asking the draft head. For this model it verified 8 copied
tokens per pass; fastnano verifies up to 16. This is where the 250-277 tok/s on file rewrites comes from.
`copydraft.py` is an experimental policy for when to copy, off by default.

**8. Prompt processing** (`hook.py`). Most of the gain over llama.cpp here is oMLX itself. fastnano raises the chunk
size from 2,048 to 4,096 tokens: every chunk reads all 512 experts of all 28 MoE layers once (48 GB), so larger chunks
spend less time per token on those reads (+6-11% on long cold prompts, about 3 GB more memory while a prompt is
processed).

### What each step bought

Time of one cycle on prose with one draft, measured by replaying a recorded generation so that every variant sees the
same tokens (`opt/loop_ab.py`, numbers from the work log):

| Build | ms per cycle |
|---|---|
| oMLX 0.8.8 as shipped | 18.10 |
| + sparse expert down projection | 17.36 |
| + two-stage output head | 16.45 |
| + cheap draft head | 15.93 |
| + acceptance test on 64 candidates | 15.79 |

In this replay 18.10 ms is 87 tok/s and 15.79 ms is 100 tok/s (about 1.58 tokens per cycle). The later steps (fused
router and mixer front, counting top-64, compiled acceptance test, drafts chained for every outcome) brought the cycle
to 15.1 ms, and starting the next pass earlier took the live loop from 94 to 98 tok/s at the time. Through the server
prose now measures 96-103 tok/s.

### Loading

The overlay is loaded by `opt/fastnano/serve.py`, which arms the hooks and then runs oMLX's own `serve` command. It
installs itself when oMLX finishes loading a checkpoint of this architecture; other models in the same server run
stock oMLX. Every part has its own switch (`FASTNANO_*`, listed in the header of `serve-fast.sh`).

### Tried and dropped

`opt/NOTES.md` is the work log: every measurement, and every approach that was tried and dropped with its numbers.
Among the dropped ones: a provably exact screen for the output head (the rigorous error bound leaves tens of thousands
of tokens to recompute), reading each expert once for all rows of a pass (bit-identical but not faster: the MXFP4 kernel
is limited by decode compute, not by reads), one long-lived kernel for several dependent stages, tree and sibling
drafts, reshaping the draft distribution, a 1-bit screen for the output head, and table-lookup MXFP4 decoding.

## Checks

Run with `~/models/mistral-5-nano/.venv/bin/python` from `opt/` (MODEL = `../mlx/nano-q8g64`):

- `./rt_test.sh` (with `SKIP=ABC DEPTHS="1 2"`): seeded identity. Expected hashes at N=400: depth 1 story
  `29c8da06257e`, code `9ada9a3a54cc`; depth 2 story `8f7d64d66e28`, code `7cc8d505be3b`.
- `val/cmp_fast.py MODEL`: target-side accuracy against the llama.cpp reference.
- `test_loop_consistency.py MODEL edit_file extract` and `test_wide_rollback.py MODEL`: loop and rollback correctness.
- With the server running: `srv_robust.py`, `srv_seed.py`, `srv_cache.py`, `srv_copy.py`, and
  `python3 ../bench/bench.py http://127.0.0.1:8282/v1/chat/completions nano-q8g64 LABEL out.json` for speed.
- `rt_ab.py` compares kernel changes in one process on identical token sequences. Draft policies must be compared by
  replay (`copy_rec.py`, then `copy_sim2.py`) or over several seeds, because the text diverges between policies.

A busy machine shows as long-prompt processing under about 3,100 tok/s; repeat such runs.

The llama.cpp baseline can be reproduced with a Metal build of llama.cpp in `src/llama.cpp` and the model's GGUF:
`GGUF_DIR=/path/to/gguf ./serve.sh` serves it on port 8181, and `GGUF_DIR=/path/to/gguf bench/run_long_src.sh` runs
the long-prompt case.

## Hardware scope

Apple silicon only: it is MLX and Metal code. It was written, measured and tuned on an M5 Max, and it has not been run
on anything else. Nothing in the kernels is specific to the M5, so other Apple silicon Macs with enough memory should
run it, but the tuning (kernel thread layouts, where the head screen stops paying, the prompt chunk size, the cost
model for copied drafts) came from this GPU, and the prompt-processing gain leans on MLX's use of the M5 GPU's neural
accelerators. It only applies to this model architecture.

## Not in this repository

Model weights (`official/`, `mlx/`), the Python environment (`.venv/`), the llama.cpp checkout used for the baseline
(`src/`), the server's home directory with its prefix cache (`opt/omlx-home/`) and the large captured arrays under
`opt/val/`.

## Credits and license

Apache-2.0, see `LICENSE` and `NOTICE`. Built on [oMLX](https://github.com/jundot/omlx) (Apache-2.0); parts of the
overlay adapt oMLX's MTP generation loop. The model is Mistral's and comes under its own license.
