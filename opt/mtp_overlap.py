#!/usr/bin/env python3
"""Offline: how good is the built-in MTP draft head?  Generates model samples (temp 1, min_p .005), then teacher-forces the main model
and the depth-1 MTP head over them and reports the speculative-sampling acceptance  sum_x min(p(x), q(x))  for several draft variants."""
import sys, time, json, numpy as np, mlx.core as mx
from omlx.patches.mistral_large5.loading import load
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
tok = proc.tokenizer if hasattr(proc, 'tokenizer') else proc
MINP = 0.005
def trunc(lp, minp=MINP):       # log-probs -> min_p truncated, renormalised log-probs
    keep = lp >= (lp.max(-1, keepdims=True) + np.log(minp)) if minp else mx.ones_like(lp).astype(mx.bool_)
    lp = mx.where(keep, lp, -mx.inf); return lp - mx.logsumexp(lp, axis=-1, keepdims=True)
def logsm(z): z = z.astype(mx.float32); return z - mx.logsumexp(z, axis=-1, keepdims=True)
PROMPTS = {
 'story': "Write an original short story of about 700 words about a lighthouse keeper who finds a radio that only receives tomorrow's weather.",
 'code': "Write a Python module implementing an LRU cache class with get/put, a TTL option, thread safety, full type hints, docstrings, and a set of unittest tests. Code only.",
 'explain': "Explain how a transformer language model generates text, step by step, for a technical reader. About 500 words.",
}
NGEN = int(sys.argv[2]) if len(sys.argv) > 2 else 900
out = {}
for name, prompt in PROMPTS.items():
    text = tok.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True, tokenize=False, reasoning_effort='low')
    ids = tok.encode(text, add_special_tokens=False)
    ids = list(ids['input_ids'] if isinstance(ids, dict) else ids); n0 = len(ids)
    if name == 'story': print('prompt head:', repr(text[:160]), ids[:12], flush=True)
    cache = lm.make_cache(); mx.random.seed(7)
    o = lm(mx.array([ids]), cache=cache); lp = trunc(logsm(o.logits[:, -1]))
    for _ in range(NGEN):
        t = mx.random.categorical(lp); ids.append(t.item())
        if ids[-1] == 2: break
        lp = trunc(logsm(lm(t[None], cache=cache).logits[:, -1]))
    T = len(ids); x = mx.array([ids])
    o = lm(x, cache=lm.make_cache(), return_hidden=True)
    h = o.hidden_states; P = logsm(o.logits[0])                         # P[t] = main log p(x[t+1] | x[<=t])
    emb = lm.model.embed_tokens(x)
    oh = lm.mtp(emb[:, 1:], h[:, :-1], cache=None)                      # oh[t] -> draft for x[t+2]
    Qe = logsm(lm._project_logits(oh)[0])                               # exact 8-bit head
    w4, s4, b4 = lm._get_mtp_draft_lm_head()
    Q4 = logsm(mx.quantized_matmul(oh[0].astype(mx.float32), w4, s4.astype(mx.float32), b4.astype(mx.float32), transpose=True, group_size=64, bits=4))
    mx.eval(P, Qe, Q4)
    # align: draft t (for x[t+2]) vs target P[t+1]; keep generated region only
    a = max(n0 - 1, 0); Pt = trunc(P[a + 1: T - 1]); n = Pt.shape[0]
    def acc(Q, tau=1.0, minp=MINP):
        q = Q[a: a + n] / tau; q = q - mx.logsumexp(q, axis=-1, keepdims=True); q = trunc(q, minp) if minp else q
        return mx.sum(mx.minimum(mx.exp(Pt), mx.exp(q)), axis=-1)
    res = {'n': n, 'entropy_p': float(-(mx.exp(Pt) * mx.where(mx.isinf(Pt), 0, Pt)).sum(-1).mean()),
           'p_max_mean': float(mx.exp(Pt.max(-1)).mean())}
    res['top1 agree (exact head)'] = float((mx.argmax(Qe[a:a + n], -1) == mx.argmax(Pt, -1)).mean())
    res['greedy-draft match prob  E[p(argmax q)]'] = float(mx.take_along_axis(mx.exp(Pt), mx.argmax(Qe[a:a + n], -1)[:, None], -1).mean())
    for lab, Q in (('exact', Qe), ('4bit', Q4)):
        for tau in (0.6, 0.8, 1.0, 1.2):
            res[f'overlap {lab} tau={tau}'] = float(acc(Q, tau).mean())
    res['overlap exact tau=1 no-trunc-q'] = float(acc(Qe, 1.0, 0).mean())
    # oracle ceiling given p only: 1.0 ; kl
    out[name] = res; np.save(f'val/gen_{name}.npy', np.array(ids)); json.dump({'n0': n0}, open(f'val/gen_{name}.json', 'w'))
    print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}, indent=0).replace('\n', ' '), flush=True)
json.dump(out, open('val/mtp_overlap.json', 'w'), indent=1)
