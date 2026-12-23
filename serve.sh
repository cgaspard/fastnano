#!/bin/bash
# Serve Mistral 5 Nano with the source-built llama.cpp on 127.0.0.1:8181, with vision: the baseline fastnano is measured against.
#   GGUF_DIR = folder that holds the model's MXFP4_MOE GGUF shards (MXFP4 experts, Q8_0 elsewhere) and its BF16 mmproj.
#   llama.cpp is expected at src/llama.cpp (built with Metal: src/llama.cpp/build/bin/llama-server).
# MTP is off: it was slower for prose in the 2026-12-20 benchmark (add --spec-type draft-mtp to enable).
: "${GGUF_DIR:?set GGUF_DIR to the folder that holds the NemoChonk-Nano-95B-A7B-Preview MXFP4_MOE GGUF shards and the mmproj}"
OFF="$(cd "$GGUF_DIR" && pwd)" || exit 1
cd "$(dirname "$0")"
exec src/llama.cpp/build/bin/llama-server -m "$OFF/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf" \
  --mmproj "$OFF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" \
  --host 127.0.0.1 --port 8181 -c 32768 --kv-unified -ngl 99 --alias mistral-5-nano --jinja \
  --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0
