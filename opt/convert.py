#!/usr/bin/env python3
"""Convert the official Mistral 5 Nano release (params.json + consolidated-*.safetensors) into an MLX checkpoint
that oMLX's mistral_large5 runtime loads.
  - routed experts: native MXFP4 bytes passed through untouched (exact)
  - trunk matrices that are Q8_0 in the GGUF: 8-bit affine (group 64 = same 8.5 bits/weight as Q8_0), scale/bias
    rounded to bf16 *before* the codes are chosen, so the stored weights are a consistent 8-bit quantization
  - router gate, embeddings, norms, small GDP matrices: bf16 as released (>= GGUF precision)
Run with the oMLX python (.venv/bin/python).  usage: convert.py <out_dir> [--gs 64] [--trunk q8|bf16]
"""
import json, re, sys, os, time, argparse
from pathlib import Path
import numpy as np
import mlx.core as mx
from omlx.patches.mistral_large5 import oq as moq
from omlx.patches.mistral_large5.config import ModelConfig, blocks_of_sublayers

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--gs', type=int, default=64)
ap.add_argument('--trunk', default='q8'); ap.add_argument('--src', default=os.path.expanduser('~/models/mistral-5-nano/official'))
args = ap.parse_args()
SRC, OUT, GS = Path(args.src), Path(args.out), args.gs
OUT.mkdir(parents=True, exist_ok=True)
params = json.loads((SRC / 'params.json').read_text())
cfg = ModelConfig.from_mistral_params(params); cfg.vision_config = None
cfgd = cfg.to_dict()
text = cfgd['text_config']
blocks = blocks_of_sublayers(text['hybrid_layer_pattern'])
sanitize = moq.sanitizer(cfgd, text_only=True)

raw = {}
for shard in sorted(SRC.glob('consolidated-*.safetensors')):
    raw.update(mx.load(str(shard)))          # lazy
print('release tensors:', len(raw))

Q8_SUFFIX = ('.self_attn.wqkv_gate.weight', '.self_attn.qkv_proj.weight', '.self_attn.o_proj.weight',
             '.mlp.routed_expert_down_proj.weight', '.mlp.routed_expert_up_proj.weight',
             '.mlp.shared_experts.w1.weight', '.mlp.shared_experts.w2.weight', '.mlp.w1.weight', '.mlp.w2.weight',
             '.self_attn.indexer.wq_b.weight', 'lm_head.weight', '.mtp.eagle_linear.weight')
quant_spec = {}
stats = []

def quant8(name, w):
    """8-bit affine, w ~= q*s + b with q in 0..255; s,b representable in bf16; returns packed uint32, s, b."""
    w = w.astype(mx.float32); o, i = w.shape
    g = w.reshape(o, i // GS, GS)
    lo = g.min(-1); hi = g.max(-1)
    b = lo.astype(mx.bfloat16)
    s = mx.maximum((hi - b.astype(mx.float32)) / 255.0, 1e-12).astype(mx.bfloat16)
    sf = s.astype(mx.float32)[..., None]; bf = b.astype(mx.float32)[..., None]
    q = mx.clip(mx.round((g - bf) / sf), 0, 255)
    err = (q * sf + bf - g)
    snr = 10 * mx.log10(mx.sum(g * g) / mx.maximum(mx.sum(err * err), 1e-30))
    # Q8_0 reference error on the same tensor (blocks of 32, symmetric, fp16 scale)
    g32 = w.reshape(o, i // 32, 32); d = (mx.abs(g32).max(-1, keepdims=True) / 127).astype(mx.float16).astype(mx.float32)
    e0 = mx.clip(mx.round(g32 / mx.where(d == 0, 1, d)), -127, 127) * d - g32
    snr0 = 10 * mx.log10(mx.sum(g32 * g32) / mx.maximum(mx.sum(e0 * e0), 1e-30))
    packed = q.astype(mx.uint8).reshape(o, i).view(mx.uint32)
    mx.eval(packed, s, b, snr, snr0)
    stats.append((name, snr.item(), snr0.item(), o * i))
    return packed, s, b

def emit(out):
    final = {}
    for name, v in out.items():
        stem = name.removesuffix('.weight')
        if '.switch_mlp.' in name and name.endswith('.weight'):
            final[name] = v.view(mx.uint32)                      # MXFP4 nibbles, native
            quant_spec[stem] = {'bits': 4, 'group_size': 32, 'mode': 'mxfp4'}
        elif name.endswith('.scales'):
            final[name] = v
        elif args.trunk == 'q8' and name.endswith(Q8_SUFFIX) and v.ndim == 2:
            final[name], final[stem + '.scales'], final[stem + '.biases'] = quant8(name, v)
            quant_spec[stem] = {'bits': 8, 'group_size': GS, 'mode': 'affine'}
        else:
            final[name] = v
    return final

def split_scales(keys):
    w, sc = {}, {}
    for k in keys:
        (sc if k.endswith('.weight_scale') else w)[k] = raw[k]
    return w, sc

def expert_scales(sc, stem_of):
    groups = {}
    for k, v in sc.items():
        m = re.fullmatch(r'(mtp_layers|layers)\.(\d+)\.experts\.(\d+)\.(w[12])\.weight_scale', k)
        groups.setdefault((stem_of(m[1], int(m[2])), m[4]), {})[int(m[3])] = v
    return {f'{stem}.mlp.switch_mlp.{p}.scales': mx.stack([mem[i] for i in range(text['n_routed_experts'])])
            for (stem, p), mem in groups.items()}

def stem_of(kind, idx):
    return f'language_model.mtp.layers.{idx}' if kind == 'mtp_layers' else f'language_model.model.layers.{blocks[idx]}'

by_block, mtp_keys, top_keys = {}, [], []
for k in raw:
    if k.startswith(('vision_encoder.', 'patch_merger.', 'pre_mm_projector_norm.', 'vision_language_adapter.')): continue
    if m := re.match(r'layers\.(\d+)\.', k): by_block.setdefault(blocks[int(m[1])], []).append(k)
    elif k.startswith('mtp_layers.'): mtp_keys.append(k)
    else: top_keys.append(k)

t0 = time.time(); n_shard = 0
def write(keys, label):
    global n_shard
    w, sc = split_scales(keys)
    out = sanitize(w); out.update(expert_scales(sc, stem_of))
    final = emit(out)
    mx.eval(list(final.values()))
    n_shard += 1
    mx.save_safetensors(str(OUT / f'model-{n_shard:05d}.safetensors'), final, metadata={'format': 'mlx'})
    nb = sum(v.nbytes for v in final.values())
    print(f'[{time.time()-t0:6.0f}s] {label}: {len(final)} tensors {nb/1e9:.2f} GB', flush=True)
    del final, out; mx.clear_cache()

write(top_keys, 'top')
write(mtp_keys, 'mtp')
for b in sorted(by_block): write(by_block[b], f'block {b}')

cfgd['quantization'] = {'group_size': GS, 'bits': 8, 'mode': 'affine', **quant_spec}
cfgd['quantization_config'] = cfgd['quantization']
(OUT / 'config.json').write_text(json.dumps(cfgd, indent=1))
moq.write_sidecars(SRC, OUT, cfgd)
worst = sorted(stats, key=lambda s: s[1] - s[2])[:8]
tot = sum(s[3] for s in stats)
print('trunk 8-bit tensors:', len(stats), 'params %.2fB' % (tot / 1e9),
      'mean SNR ours %.2f dB vs Q8_0 %.2f dB' % (sum(s[1]*s[3] for s in stats)/tot, sum(s[2]*s[3] for s in stats)/tot))
for s in worst: print('  worst vs Q8_0: %-70s ours %.2f  q8_0 %.2f' % s[:3])
(OUT / 'convert-stats.json').write_text(json.dumps(stats))
print('done', OUT)
