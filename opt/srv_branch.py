#!/usr/bin/env python3
"""Prefix-cache behaviour when a prompt shares a long prefix with an earlier one and then differs (same document, another
question): how much is reused, and are the answers right?  Needs a running server."""
import json, time, os, urllib.request, random
URL = 'http://localhost:8282/v1/chat/completions'; MODEL = 'nano-q8g64'
tr = open(os.path.expanduser('~/models/mistral-5-nano/tests/incident.txt')).read()
doc = f"[doc {random.randint(0, 10**9)}]\n" + "\n\n".join(f"--- DAY {d} ---\n" + tr.replace("Lakeview", f"Lakeview (day {d})") for d in range(1, 5))
def chat(q, tag, max_tokens=120):
    body = {"model": MODEL, "messages": [{"role": "user", "content": doc + "\n\n" + q}], "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
            "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 0}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); t1 = t2 = None; usage = None; content = ''
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]': continue
            ev = json.loads(line[5:])
            if ev.get('usage'): usage = ev['usage']
            for ch in ev.get('choices', []):
                d = ch.get('delta', {}); txt = (d.get('content') or '') + (d.get('reasoning_content') or '')
                if txt: t2 = time.time(); t1 = t1 or t2; content += d.get('content') or ''
    pt, ct = usage.get('prompt_tokens'), usage.get('completion_tokens'); cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    print(f'{tag:34s} prompt {pt} tok (cached {cached}), first token after {t1 - t0:5.2f}s, {ct} tok at {(ct - 1) / max(t2 - t1, 1e-6):6.1f} tok/s | {content.strip()[:100]!r}', flush=True)
chat("On day 3, what time was the first event involving the stage riser? Answer in one sentence.", 'question 1 (cold document)')
chat("Who knocked the stage riser over, and where? Answer in one sentence.", 'question 2 (same document)')
chat("On day 2, what time did the custodian report on the radio about the riser? One sentence.", 'question 3 (same document)')
chat("Who knocked the stage riser over, and where? Answer in one sentence.", 'question 2 again')
