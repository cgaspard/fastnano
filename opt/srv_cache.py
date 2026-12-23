#!/usr/bin/env python3
"""Multi-turn conversation over a long prompt against a running server: does the prefix cache spare the reprocessing,
and do speed and answers hold with it on?"""
import json, sys, time, os, urllib.request
URL = 'http://localhost:8282/v1/chat/completions'; MODEL = 'nano-q8g64'
tr = open(os.path.expanduser('~/models/mistral-5-nano/tests/incident.txt')).read()
doc = "\n\n".join(f"--- DAY {d} ---\n" + tr.replace("Lakeview", f"Lakeview (day {d})") for d in range(1, 5))
def chat(messages, max_tokens=300, tag=''):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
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
    pt, ct = usage.get('prompt_tokens'), usage.get('completion_tokens')
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    print(f'{tag:28s} prompt {pt} tok (cached {cached}), first token after {t1 - t0:5.2f}s, {ct} tok at {(ct - 1) / max(t2 - t1, 1e-6):6.1f} tok/s | {content.strip()[:110]!r}', flush=True)
    return content
m = [{"role": "user", "content": doc + "\n\nOn day 3, what time was the first event involving the stage riser? Answer in one sentence."}]
a1 = chat(m, tag='turn 1 (cold)')
m += [{"role": "assistant", "content": a1}, {"role": "user", "content": "And on day 2, what happened at 09:06:02? One sentence."}]
a2 = chat(m, tag='turn 2')
m += [{"role": "assistant", "content": a2}, {"role": "user", "content": "Write a 150-word summary of day 1 for a shift handover."}]
a3 = chat(m, 500, tag='turn 3 (longer answer)')
chat(m[:1], tag='turn 1 again')
chat([{"role": "user", "content": "Write a limerick about a cache."}], 200, tag='unrelated short prompt')
