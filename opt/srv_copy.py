#!/usr/bin/env python3
"""Copy-heavy requests against the running server (file edit, extraction, quoting): client-side speed.
usage: srv_copy.py [case ...]   (cases from copy_cases.py; needs the oMLX python, .venv/bin/python, for the prompt texts)"""
import json, sys, time, urllib.request, random
from copy_cases import CASES
URL = 'http://localhost:8282/v1/chat/completions'
for name in sys.argv[1:] or ['edit_file', 'extract', 'quote_qa', 'config_edit']:
    text, n = CASES[name]
    for rep in range(2):
        body = {"model": "nano-q8g64", "messages": [{"role": "user", "content": f"[run {random.randint(0, 10**9)}]\n" + text}], "max_tokens": n, "stream": True,
                "stream_options": {"include_usage": True}, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 0}
        t0 = time.perf_counter(); first = last = None; usage = None; out = ''
        with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900) as r:
            for line in r:
                if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]': continue
                d = json.loads(line[6:])
                if d.get('usage'): usage = d['usage']
                ch = d.get('choices') or []
                if ch:
                    txt = (ch[0]['delta'].get('content') or '') + (ch[0]['delta'].get('reasoning_content') or '')
                    if txt:
                        now = time.perf_counter(); first = first or now; last = now; out += ch[0]['delta'].get('content') or ''
        ct = usage['completion_tokens']; pt = usage['prompt_tokens']
        print(f'{name:12s} rep {rep}: prompt {pt} tok ({pt / (first - t0):.0f} tok/s), {ct} tokens at {(ct - 1) / (last - first):6.1f} tok/s | answer tail: {out[-60:]!r}', flush=True)
