#!/bin/zsh
# usage: serve_bench.sh TAG 'JSON model-setting overrides' [fast|stock] [cases...]
TAG=$1; OVR=${2:-'{}'}; MODE=${3:-stock}; shift 3 2>/dev/null; CASES=(${@:-story code})
OPT=~/models/mistral-5-nano/opt; PY="${FASTNANO_PYTHON:-$HOME/models/mistral-5-nano/.venv/bin/python}"
cd $OPT
python3 - "$OVR" <<'PY'
import json, sys, os
p = os.path.expanduser('~/models/mistral-5-nano/opt/omlx-home/model_settings.json')
base = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 0, "max_context_window": 131072, "mtp_enabled": True, "skip_vision_encoder": True, "is_default": True}
base.update(json.loads(sys.argv[1]))
json.dump({"version": 1, "models": {"nano-q8g64": base}}, open(p, 'w'), indent=1)
PY
: > omlx-home/serve.log
if [[ $MODE == fast ]]; then ENTRY=($PY fastnano/serve.py); else ENTRY=($PY -m omlx.cli); fi
nohup $ENTRY serve --model-dir ~/models/mistral-5-nano/mlx --port 8282 --base-path $OPT/omlx-home --headless --no-cache --memory-guard off > omlx-home/serve.log 2>&1 &
PID=$!; echo $PID > omlx-home/serve.pid
for i in {1..90}; do curl -s -m 2 localhost:8282/v1/models >/dev/null 2>&1 && break; sleep 1; done
for c in $CASES; do ONLY=$c python3 ~/models/mistral-5-nano/bench/bench.py http://localhost:8282/v1/chat/completions nano-q8g64 "$TAG" r_${TAG}_$c.json 2>&1 | python3 -c "
import sys, json
for l in sys.stdin:
    try: r = json.loads(l)
    except Exception: print(l.rstrip()[:200]); continue
    if r['case'] != 'warmup': print(f\"  {r['engine']:28s} {r['case']:7s} rep{r['rep']}  prefill {r['prefill_tok_s']} tok/s  decode {r['decode_tok_s']} tok/s  ({r['completion_tokens']} tok)\")
"; done
grep -a "fastnano\|MTP stats\|mtp.*accept" omlx-home/serve.log | tail -8 | cut -c1-330
kill $PID 2>/dev/null; sleep 3; kill -0 $PID 2>/dev/null && kill -9 $PID
