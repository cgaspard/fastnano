#!/usr/bin/env python3
"""Cold long prompts against a running server: prompt-processing and decode speed by prompt length, answer check, and the
server's memory footprint.  usage: srv_long.py SERVER_PID days [days...]   (one "day" of the incident log = ~2,900 tokens)"""
import json, sys, time, os, urllib.request, random, subprocess, re
URL = 'http://localhost:8282/v1/chat/completions'; MODEL = 'nano-q8g64'
pid = sys.argv[1]
tr = open(os.path.expanduser('~/models/mistral-5-nano/tests/incident.txt')).read()
def footprint():
    out = subprocess.run(['/usr/bin/footprint', '-p', pid], capture_output=True, text=True).stdout
    cur = re.search(r'phys_footprint:\s*([\d.]+ \w+)', out); peak = re.search(r'phys_footprint_peak:\s*([\d.]+ \w+)', out)
    return (cur.group(1) if cur else '?'), (peak.group(1) if peak else '?')
def ask(days, max_tokens=150):
    target = random.randint(2, days - 1)
    doc = "\n\n".join(f"--- DAY {d} ---\n" + tr.replace("Lakeview", f"Lakeview (day {d})") for d in range(1, days + 1))
    q = f"\n\nOn day {target}, what time was the first event involving the stage riser? Answer in one sentence."
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"[run {random.randint(0, 10**9)}]\n" + doc + q}], "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 0}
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
    pt, ct = usage.get('prompt_tokens'), usage.get('completion_tokens'); cur, peak = footprint()
    print(f'{days:3d} days: prompt {pt:6d} tok, first token after {t1 - t0:6.2f} s = {pt / (t1 - t0):6.0f} tok/s, then {ct} tok at {(ct - 1) / max(t2 - t1, 1e-6):6.1f} tok/s | '
          f'footprint {cur} (peak {peak}) | {content.strip()[:90]!r}', flush=True)
for d in sys.argv[2:]:
    ask(int(d))
