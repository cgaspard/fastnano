#!/usr/bin/env python3
"""Seeded requests must repeat: same prompt + seed twice (and a different seed once) against a running server."""
import json, sys, hashlib, urllib.request
URL = 'http://localhost:8282/v1/chat/completions'
def call(prompt, seed, n=300):
    body = {"model": "nano-q8g64", "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "stream": False, "seed": seed}
    r = json.loads(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300).read())
    m = r["choices"][0]["message"]; return (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
for name, p in (("story", "Write a short story about a robot learning to paint."), ("code", "Write a Python class implementing an LRU cache with get and put.")):
    a, b, c = call(p, 7), call(p, 7), call(p, 8)
    h = lambda t: hashlib.sha1(t.encode()).hexdigest()[:10]
    print(f'{name}: seed 7 -> {h(a)}, seed 7 again -> {h(b)} ({"SAME" if a == b else "DIFFERENT"}), seed 8 -> {h(c)} ({"differs" if c != a else "same?!"}); {len(a)} chars')
