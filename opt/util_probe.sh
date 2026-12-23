#!/bin/zsh
# sample GPU utilization while a generation runs on the server at :8282
( for i in {1..40}; do ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -o '"Device Utilization %"=[0-9]*' | cut -d= -f2 | tr '\n' ' '; sleep 0.5; done; echo ) &
ONLY=${1:-story} python3 ~/models/mistral-5-nano/bench/bench.py http://localhost:8282/v1/chat/completions nano-q8g64 probe /tmp/probe.json 2>&1 | grep -v warmup | python3 -c "
import sys, json
for l in sys.stdin:
    try: r = json.loads(l); print(r['case'], r['decode_tok_s'])
    except Exception: pass"
wait
