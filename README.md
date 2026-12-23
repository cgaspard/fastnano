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

## What it changes

- **Kernels** (`opt/fastnano/kernels.py`, `router.py`, `gdpconv.py`, `overlay.py`): Metal kernels for the routed
  experts' sparse down-projection, the router and the front of the GDP mixer blocks.
- **Output head** (`head.py`, `topk.py`): a screen that finds the tokens that can pass min-p and computes exact logits
  only for those. Used for passes of up to 4 rows.
- **Draft head** (`draft.py`, `mtpfold.py`, `minp.py`): the same idea for the MTP draft head, plus a compact sampler.
- **Generation loop** (`runtime.py`): the next verify pass is built while the GPU is still busy, drafts are prepared
  for either outcome of the pending verification, and the draft depth adapts to the acceptance rate.
- **Copied drafts**: oMLX drafts by copying when the output repeats the prompt or earlier output. For this model it
  verified 8 rows per pass; fastnano verifies up to 16. `copydraft.py` is an experimental copy policy, off by default.
- **Prompt processing** (`hook.py`): 4,096-token chunks instead of 2,048.

The overlay is loaded by `opt/fastnano/serve.py`, which arms the hooks and then runs oMLX's own `serve` command. It
installs itself when oMLX finishes loading a checkpoint of this architecture; other models in the same server run
stock oMLX.

`opt/NOTES.md` is the work log: every measurement, and every approach that was tried and dropped with its numbers.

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
