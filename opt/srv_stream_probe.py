#!/usr/bin/env python3
"""Where does a streamed request's time go? Arrival time of every streamed chunk for one request.
usage: srv_stream_probe.py [max_tokens] [prompt]"""
import json, sys, time, urllib.request
URL = 'http://localhost:8282/v1/chat/completions'
n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
prompt = sys.argv[2] if len(sys.argv) > 2 else 'Write a limerick about a cache.'
import os
body = {"model": "nano-q8g64", "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "stream": True, "stream_options": {"include_usage": True}}
body.update(json.loads(os.environ.get("EXTRA", "{}")))
for rep in range(int(os.environ.get('REPS', '3'))):
    t0 = time.perf_counter(); stamps = []; usage = None
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
        for line in r:
            if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]': continue
            d = json.loads(line[6:]); now = time.perf_counter() - t0
            if d.get('usage'): usage = d['usage']
            ch = d.get('choices') or []
            if ch and (ch[0]['delta'].get('content') or ch[0]['delta'].get('reasoning_content')): stamps.append(now)
    t_end = time.perf_counter() - t0
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    big = sorted(((g, i) for i, g in enumerate(gaps)), reverse=True)[:4]
    ct = usage['completion_tokens'] if usage else 0
    print(f'rep {rep}: {ct} tokens, {len(stamps)} text chunks; first chunk {stamps[0]:.3f}s, last chunk {stamps[-1]:.3f}s, stream end {t_end:.3f}s -> '
          f'{(ct - 1) / (stamps[-1] - stamps[0]):.1f} tok/s first-to-last chunk, {ct / t_end:.1f} tok/s whole request; median gap {1e3 * sorted(gaps)[len(gaps) // 2]:.1f} ms; '
          f'largest gaps (ms @ chunk): ' + ', '.join(f'{1e3 * g:.0f}@{i}' for g, i in big))
