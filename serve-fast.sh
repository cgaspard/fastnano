#!/bin/bash
# Serve Mistral 5 Nano with the fastnano engine on 127.0.0.1:8282 (PORT=... to change).
#   = oMLX 0.8.8 (official wheel, installed into .venv by ./setup.sh) + the overlay in opt/fastnano, on the MLX checkpoint mlx/nano-q8g64
#     (routed experts in their native MXFP4, everything else 8-bit: the same weights as the llama.cpp GGUF).
#   OpenAI-compatible API: http://127.0.0.1:8282/v1/chat/completions, model "nano-q8g64". Text only. Needs ~85 GB of RAM.
#   Sampling defaults (opt/omlx-home/model_settings.json, written on first start): temperature 1.0, top_p 1.0, min_p 0.005, MTP on.
#   The fast path covers min-p and
#   greedy sampling without logit processors; top_p / top_k / repetition penalty / JSON grammars run on the stock path.
#   Prompt prefixes are cached between requests (8 GB in memory, up to 20 GB on disk under opt/omlx-home/cache).
#   Prompts are processed in chunks of 4096 tokens (oMLX's default is 2048): +6-11% on long cold prompts, ~3 GB more memory while a
#   prompt is processed, and prefix-cache snapshots every 4096 tokens. FASTNANO_PREFILL_STEP=2048 restores the default.
#   Switches (all default on, set to 0 to disable): FASTNANO, FASTNANO_OVERLAY, FASTNANO_RUNTIME, FASTNANO_MINP, FASTNANO_UNIFIED,
#   FASTNANO_UNIFIED_DEEP, FASTNANO_POP, FASTNANO_ROWFOLD, FASTNANO_COMPACT, FASTNANO_TOPK, FASTNANO_COMPILE. FASTNANO_FIXDEPTH=n pins the draft depth.
#   Output that repeats text from the prompt or from earlier output (file edits, quotes, extraction) is drafted by copying, and the
#   copies are verified up to 16 rows per pass (oMLX's default for this model is 8): FASTNANO_COPY_ROWS=8 restores the 8-row windows,
#   FASTNANO_COPY_WIDE_MATCH=n sets the verbatim run needed before a 15-token copy (default 16). FASTNANO_HEAD_ROWS=n is the largest pass
#   that uses the screened output head (default 4; longer passes are faster with the stock head). FASTNANO_COPY_SPEC=0 drops the MTP
#   chain behind a copied window; FASTNANO_COPY_POLICY=adaptive turns on the experimental copy controller (both measured as <= 2%).
#   Stop it with Ctrl-C, or kill the PID it prints (do not pkill by name: other inference servers on the machine may share the name).
#   FASTNANO_PYTHON=/path/to/python uses another Python that has oMLX 0.8.8 installed.
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${FASTNANO_PYTHON:-$HERE/.venv/bin/python}"
OPT="$HERE/opt"
[ -x "$PY" ] || { echo "oMLX environment not found at $PY: run ./setup.sh first (or set FASTNANO_PYTHON to a Python with oMLX 0.8.8)"; exit 1; }
# First start: write the model's defaults. oMLX's own defaults leave MTP off and sample with top_p 0.95, and neither uses the fast path.
if [ ! -f "$OPT/omlx-home/model_settings.json" ]; then
  mkdir -p "$OPT/omlx-home"
  cat > "$OPT/omlx-home/model_settings.json" <<'JSON'
{"version": 1, "models": {"nano-q8g64": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 0,
  "max_context_window": 131072, "mtp_enabled": true, "skip_vision_encoder": true, "is_default": true}}}
JSON
  echo "wrote $OPT/omlx-home/model_settings.json (temperature 1.0, top_p 1.0, min_p 0.005, MTP on)"
fi
export FASTNANO_PREFILL_STEP="${FASTNANO_PREFILL_STEP:-4096}"
echo "fastnano server PID $$ -> http://127.0.0.1:${PORT:-8282}/v1 (model nano-q8g64)"
exec "$PY" "$OPT/fastnano/serve.py" serve --model-dir "$HERE/mlx" --port "${PORT:-8282}" --base-path "$OPT/omlx-home" \
  --headless --memory-guard off --paged-ssd-cache-dir "$OPT/omlx-home/cache" --paged-ssd-cache-max-size 20GB --hot-cache-max-size 8GB "$@"
