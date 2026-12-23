#!/bin/zsh
# usage: srv_prefill_probe.sh cache|nocache [extra server flags...]
# Cold prompt processing of the 11.7k-token prompt through the server (client-side time to first token), with a native
# stack sample of the server taken during the second request.
MODE=$1; shift
OPT=~/models/mistral-5-nano/opt; PY="${FASTNANO_PYTHON:-$HOME/models/mistral-5-nano/.venv/bin/python}"
SCR=${SCR:-${TMPDIR:-/tmp}}   # where the stack sample of the server is written
if [[ $MODE == cache ]]; then FLAGS=(--paged-ssd-cache-dir $OPT/omlx-home/cache --paged-ssd-cache-max-size 20GB --hot-cache-max-size 8GB); else FLAGS=(--no-cache); fi
: > $OPT/omlx-home/serve.log
nohup $PY $OPT/fastnano/serve.py serve --model-dir ~/models/mistral-5-nano/mlx --port 8282 --base-path $OPT/omlx-home --headless --memory-guard off $FLAGS "$@" > $OPT/omlx-home/serve.log 2>&1 &
PID=$!; echo $PID > $OPT/omlx-home/serve.pid
for i in {1..120}; do curl -s -m 2 localhost:8282/v1/models >/dev/null 2>&1 && break; sleep 1; done
python3 - $PID $MODE $SCR <<'PY'
import json, sys, time, urllib.request, random, os, subprocess
pid, mode, scr = sys.argv[1:4]
HERE = os.path.expanduser("~/models/mistral-5-nano/tests")
tr = open(f"{HERE}/incident.txt").read()
long_prompt = "\n\n".join(f"--- DAY {d} ---\n" + tr.replace("Lakeview", f"Lakeview (day {d})") for d in range(1, 5)) + \
  "\n\nOn day 3, what time was the first event involving the stage riser? Answer in one sentence."
def run(prompt, max_tokens):
    body = {"model": "nano-q8g64", "messages": [{"role": "user", "content": f"[run {random.randint(0, 10**9)}]\n" + prompt}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 0}
    req = urllib.request.Request("http://localhost:8282/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:"): continue
            data = line[5:].strip()
            if data == b"[DONE]": break
            ev = json.loads(data)
            if ev.get("usage"): usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if (d.get("content") or "") + (d.get("reasoning_content") or "") + (d.get("reasoning") or ""): t_first = t_first or time.time()
    return usage["prompt_tokens"], t_first - t0, time.time() - t0
run("Say hi.", 20)
for rep in range(4):
    sp = None
    if rep == 1:
        sp = subprocess.Popen(["/usr/bin/sample", pid, "4", "1", "-file", f"{scr}/sample_{mode}.txt"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(0.15)
    pt, ttft, wall = run(long_prompt, 8)
    print(f"{mode}: rep {rep}: {pt} prompt tokens, first token after {ttft:.3f} s = {pt/ttft:7.1f} tok/s, request {wall:.3f} s" + ("   (sampled)" if sp else ""), flush=True)
    if sp: sp.wait()
    time.sleep(1.0)
PY
grep -a "Cache phase timings" $OPT/omlx-home/logs/server.log | tail -1 | sed 's/.*Cache phase timings: //' | cut -c1-600
kill $PID 2>/dev/null; sleep 4; kill -0 $PID 2>/dev/null && kill -9 $PID; echo stopped
