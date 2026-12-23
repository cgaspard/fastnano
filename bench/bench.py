#!/usr/bin/env python3
"""Engine-agnostic streaming bench: client-side TTFT, prefill and decode tok/s. Usage: bench.py URL MODEL LABEL OUTJSON"""
import json, sys, time, urllib.request, random, os
URL, MODEL, LABEL, OUT = sys.argv[1:5]
HERE = os.path.expanduser("~/models/mistral-5-nano/tests")
tr = open(f"{HERE}/incident.txt").read()
long_prompt = "\n\n".join(f"--- DAY {d} ---\n" + tr.replace("Lakeview", f"Lakeview (day {d})") for d in range(1, 5)) + \
  "\n\nOn day 3, what time was the first event involving the stage riser? Answer in one sentence."
CASES = [
  ("story", "Write an original short story of about 700 words about a lighthouse keeper who finds a radio that only receives tomorrow's weather.", 1600),
  ("code", "Write a Python module implementing an LRU cache class with get/put, a TTL option, thread safety, full type hints, docstrings, and a set of unittest tests. Code only.", 1600),
  ("long8k", long_prompt, 400),
]
SAMP = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 0}
def run(name, prompt, max_tokens, rep):
    nonce = f"[run {random.randint(0, 10**9)}]\n"  # defeat prompt cache
    body = {"model": MODEL, "messages": [{"role": "user", "content": nonce + prompt}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low", **SAMP}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; t_last = None; usage = None; nchunks = 0; content = ""; rchars = 0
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
                txt = (d.get("content") or "") + (d.get("reasoning_content") or "") + (d.get("reasoning") or "")
                if txt:
                    now = time.time(); t_first = t_first or now; t_last = now; nchunks += 1
                    content += d.get("content") or ""; rchars += len((d.get("reasoning_content") or "") + (d.get("reasoning") or ""))
    pt = usage.get("prompt_tokens") if usage else None; ct = usage.get("completion_tokens") if usage else nchunks
    ttft = t_first - t0; dec = (ct - 1) / (t_last - t_first) if t_last > t_first else None
    rec = {"engine": LABEL, "case": name, "rep": rep, "prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round(ttft, 2),
           "prefill_tok_s": round(pt / ttft, 1) if pt else None, "decode_tok_s": round(dec, 1) if dec else None,
           "wall_s": round(t_last - t0, 2), "reasoning_chars": rchars, "answer_head": content.strip()[:160]}
    print(json.dumps(rec), flush=True); return rec
# warmup
run("warmup", "Say hi.", 30, 0)
ONLY = os.environ.get("ONLY"); recs = [run(n, p, m, i) for n, p, m in CASES if not ONLY or n == ONLY for i in (1, 2)]
json.dump(recs, open(OUT, "w"), indent=1)
