#!/usr/bin/env python3
"""llama.cpp self-noise: same positions, but full re-prefill of the prefix (batch path) instead of cached single-token decode."""
import json, sys, urllib.request, time
URL = 'http://127.0.0.1:8191'
def post(path, body):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
ref = json.load(open('ref_llamacpp.json')); ids = ref['ids']
out = {'ids': ids, 'pos': [], 'top': []}
t = time.time()
for p in ref['pos'][::10]:
    # poison the cache with a different first token so the prefix is fully re-evaluated in batch mode
    post('/completion', {'prompt': [1, 5], 'n_predict': 1, 'temperature': 0.0, 'cache_prompt': True})
    r = post('/completion', {'prompt': ids[:p], 'n_predict': 1, 'n_probs': 40, 'temperature': 0.0, 'cache_prompt': False,
                             'samplers': [], 'post_sampling_probs': False, 'seed': 1})
    cp = r['completion_probabilities'][0]
    out['pos'].append(p); out['top'].append([(d['id'], d['logprob']) for d in cp['top_logprobs']])
json.dump(out, open('ref_llamacpp_batch.json', 'w')); print('saved', len(out['pos']), f'{time.time()-t:.0f}s')
