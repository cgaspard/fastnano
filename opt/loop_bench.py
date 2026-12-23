#!/usr/bin/env python3
"""In-process replica of the oMLX server's generation loop (mlx-lm BatchGenerator + Lightning MTP) for fast A/B tests.

  DEPTH=2 FIXED=1 OVERLAY=1 python loop_bench.py MODEL [case ...]
"""
import os, sys, time, json, logging, re
import numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches import mlx_lm_mtp as M
DEPTH = int(os.environ.get('DEPTH', '2')); FIXED = os.environ.get('FIXED', '1') == '1'; MTP = os.environ.get('MTP', '1') == '1'
M.set_mtp_active(MTP); M.set_mtp_depth(DEPTH, fixed=FIXED); M.apply_mlx_lm_mtp_patch()
from omlx.patches.mistral_large5.loading import load
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.models.vlm import VLMModelAdapter
from omlx.utils.sampling import make_sampler
from mlx_lm.generate import BatchGenerator

PROMPTS = {
    "explain": "Explain how a transformer language model generates text, covering tokenization, embeddings, attention, the residual stream, and sampling. Aim for about 600 words.",
    "story": "Write an original short story of about 700 words about a lighthouse keeper who finds a radio that only receives tomorrow's weather.",
    "code": "Write a Python module implementing an LRU cache class with get/put, a TTL option, thread safety, full type hints, docstrings, and a set of unittest tests. Code only.",
}


class Capture(logging.Handler):
    def __init__(self): super().__init__(); self.lines = []
    def emit(self, record):
        msg = record.getMessage()
        if 'MTP[' in msg: self.lines.append(msg)
        if 'fastnano[' in msg: self.extra = (getattr(self, 'extra', '') + '\n    ' + msg).strip()


def setup(path):
    mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
    model, proc = load(path, load_mtp=MTP, load_vision=False)
    adapter = VLMModelAdapter(model)
    cap = Capture(); lg = logging.getLogger(bg.__name__); lg.addHandler(cap); lg.setLevel(logging.INFO)
    return model, proc, adapter, cap


def encode(proc, text):
    tok = getattr(proc, 'tokenizer', proc)
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, 'input_ids'): ids = ids['input_ids']
    return list(ids)


def generate(adapter, prompt_ids, max_tokens, seed, sampler=None, stop=None, on_token=None):
    mx.random.seed(seed)
    sampler = sampler or make_sampler(temp=float(os.environ.get('TEMP', '1.0')), top_p=1.0, min_p=float(os.environ.get('MINP_P', '0.005')), top_k=0)
    gen = BatchGenerator(model=adapter, max_tokens=max_tokens, stop_tokens=stop, sampler=sampler, logits_processors=[],
                         prefill_batch_size=1, completion_batch_size=8, prefill_step_size=2048)
    gen._old_wired_limit = None
    t0 = time.perf_counter()
    gen.insert([list(prompt_ids)], max_tokens=[max_tokens])
    toks, stamps = [], []
    done = False
    while not done:
        for r in gen.next_generated():
            toks.append(int(r.token)); stamps.append(time.perf_counter())
            if on_token: on_token(r)
            if r.finish_reason: done = True
    gen.close()
    ttft = stamps[0] - t0
    rate = (len(toks) - 1) / (stamps[-1] - stamps[0]) if len(toks) > 1 else 0.0
    return toks, ttft, rate


def stats_of(line):
    out = {}
    for k in ('cycles', 'accept_rate', 'tok_per_cycle'):
        m = re.search(k + r'[=:]\s*([0-9.]+)', line)
        if m: out[k] = float(m.group(1))
    m = re.search(r'timing\[(.*?)\]', line)
    if m: out['timing'] = m.group(1)
    return out


if __name__ == '__main__':
    path = sys.argv[1]; cases = sys.argv[2:] or ['story', 'code']
    model, proc, adapter, cap = setup(path)
    lm = model.language_model
    if os.environ.get('OVERLAY', '0') == '1':
        from fastnano import overlay
        overlay.install(lm, verbose=True)
    RT = None
    if os.environ.get('MINP', '0') == '1':
        from fastnano import minp
        minp.install(verify=True, draft=True)
    if os.environ.get('RT', '0') == '1':
        from fastnano import runtime as RT
        RT.install(lm)
        logging.getLogger('fastnano').addHandler(cap)
        logging.getLogger('fastnano').setLevel(logging.INFO)
    N = int(os.environ.get('N', '600')); REPS = int(os.environ.get('REPS', '2'))
    generate(adapter, encode(proc, 'Say hi.'), 24, 0)
    for case in cases:
        ids = encode(proc, PROMPTS[case])
        for rep in range(REPS):
            alt = ''
            if os.environ.get('ALT'):                      # e.g. ALT=1f,2f,3a : cycle depth configs per rep (f = fixed, a = adaptive)
                alt = os.environ['ALT'].split(',')[rep % len(os.environ['ALT'].split(','))]
                lm._omlx_mtp_depth = int(alt[:-1]); lm._omlx_mtp_depth_fixed = alt[-1] == 'f'
            cap.lines.clear()
            seed = 1234 + (rep if os.environ.get('SAMESEED', '0') != '1' else 0)
            cap.extra = ''
            toks, ttft, rate = generate(adapter, ids, N, seed)
            line = cap.lines[-1] if cap.lines else ''
            import hashlib
            h = hashlib.sha1(np.asarray(toks, dtype=np.int64).tobytes()).hexdigest()[:12]
            print(f'{case:6s} {alt} rep{rep} seed {seed} prompt {len(ids)} tok, {len(toks)} generated, prefill {len(ids)/ttft:.0f} tok/s, decode {rate:.1f} tok/s  sha {h}', flush=True)
            if line: print('   ', line[:400])
            if cap.extra: print('   ', cap.extra)
            if os.environ.get('DUMP'):
                np.save(os.path.join(os.environ['DUMP'], f'{case}_{seed}.npy'), np.asarray(toks, dtype=np.int64))
