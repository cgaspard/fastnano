#!/usr/bin/env python3
"""Collect reference next-token log-probs from a running llama-server (teacher-forced, one request per position)."""
import json, sys, urllib.request, time
URL = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8191'
NPROBS = 40
def post(path, body):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
text = open('val_text.txt').read()
ids = post('/tokenize', {'content': text, 'add_special': True})['tokens']
print('tokens', len(ids), 'first', ids[:8])
START, STEP = 32, 1
positions = list(range(START, min(len(ids), 1536), STEP))
out = {'ids': ids, 'pos': [], 'top': []}
t = time.time()
for n, p in enumerate(positions):
    r = post('/completion', {'prompt': ids[:p], 'n_predict': 1, 'n_probs': NPROBS, 'temperature': 0.0, 'cache_prompt': True,
                             'samplers': [], 'post_sampling_probs': False, 'seed': 1})
    cp = r['completion_probabilities'][0]
    top = [(d['id'], d['logprob']) for d in cp['top_logprobs']]
    out['pos'].append(p); out['top'].append(top)
    if n % 200 == 0: print(n, p, 'actual', ids[p], 'top1', top[0], f'{time.time()-t:.0f}s', flush=True)
json.dump(out, open('ref_llamacpp.json', 'w'))
print('saved', len(out['pos']), 'positions', f'{time.time()-t:.0f}s')
