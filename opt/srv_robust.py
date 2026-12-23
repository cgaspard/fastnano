#!/usr/bin/env python3
"""Robustness pass against a running fastnano server: sampler variants, concurrency, stop sequences, logprobs, tiny limits."""
import json, sys, time, threading, urllib.request
URL = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:8282/v1/chat/completions'
MODEL = sys.argv[2] if len(sys.argv) > 2 else 'nano-q8g64'
def call(tag, prompt, **kw):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 120, "stream": False}
    body.update(kw)
    t = time.time()
    try:
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=300).read())
        ch = r["choices"][0]; txt = (ch["message"].get("content") or "") + (ch["message"].get("reasoning_content") or "")
        u = r.get("usage", {})
        out = f'OK   {tag:34s} {u.get("completion_tokens")} tok in {time.time()-t:5.1f}s finish={ch.get("finish_reason")} text={txt[:60]!r}'
    except Exception as e:
        out = f'FAIL {tag:34s} {type(e).__name__}: {str(e)[:120]}'
    print(out, flush=True); return out
P = "Write a short paragraph about a lighthouse keeper who finds a message in a bottle."
C = "Write a Python function that merges two sorted lists into one sorted list, with a docstring."
call("default sampler", P)
call("greedy (temperature 0)", P, temperature=0)
call("temperature 0.7", P, temperature=0.7)
call("top_p 0.9", P, top_p=0.9)
call("top_k 40", P, top_k=40)
call("min_p 0.05 temp 0.8", P, min_p=0.05, temperature=0.8)
call("repetition_penalty 1.1", P, repetition_penalty=1.1)
call("stop sequence", "Count from 1 to 30 separated by commas.", stop=["15"])
call("logprobs", P, logprobs=True, top_logprobs=3, max_tokens=40)
for n in (1, 2, 3, 5):
    call(f"max_tokens {n}", P, max_tokens=n)
call("seeded", P, seed=7); call("seeded again", P, seed=7)
call("json mode", "Return a JSON object with keys name and age for a fictional person.", response_format={"type": "json_object"})
res = []
ths = [threading.Thread(target=lambda i=i: res.append(call(f"concurrent {i}", C if i % 2 else P, max_tokens=200))) for i in range(3)]
[t.start() for t in ths]; [t.join() for t in ths]
call("after concurrency", C, max_tokens=200)
# streaming
body = {"model": MODEL, "messages": [{"role": "user", "content": C}], "max_tokens": 150, "stream": True}
req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
n = 0
for line in urllib.request.urlopen(req, timeout=300):
    if line.startswith(b"data: ") and b"[DONE]" not in line: n += 1
print(f'OK   streaming                          {n} chunks')
