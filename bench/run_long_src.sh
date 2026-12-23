#!/bin/bash
# llama.cpp baseline on the long prompt (source build), with and without llama.cpp's own MTP drafting.
#   GGUF_DIR = folder that holds the model's MXFP4_MOE GGUF shards and its BF16 mmproj.
: "${GGUF_DIR:?set GGUF_DIR to the folder that holds the NemoChonk-Nano-95B-A7B-Preview MXFP4_MOE GGUF shards and the mmproj}"
OFF="$(cd "$GGUF_DIR" && pwd)" || exit 1
B=~/models/mistral-5-nano/bench; cd $B
SRV=~/models/mistral-5-nano/src/llama.cpp/build/bin/llama-server
for mode in mtp nomtp; do flag=""; [ $mode = mtp ] && flag="--spec-type draft-mtp"
  $SRV -m "$OFF/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf" --mmproj "$OFF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" --host 127.0.0.1 --port 8181 -c 32768 -np 4 --kv-unified -ngl 99 --alias nano --jinja --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0 $flag > srv_long_$mode.log 2>&1 &
  P=$!; for i in $(seq 1 90); do curl -s 127.0.0.1:8181/health | grep -q ok && break; kill -0 $P 2>/dev/null || { echo "server died"; tail -3 srv_long_$mode.log; exit 1; }; sleep 2; done
  ONLY=long8k python3 -I bench.py http://127.0.0.1:8181/v1/chat/completions nano "llama.cpp src $mode" clean_src_long_$mode.json | cut -c1-200
  kill $P; wait $P 2>/dev/null; sleep 4
done; echo LONG_DONE
