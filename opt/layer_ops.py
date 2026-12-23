#!/usr/bin/env python3
"""List the primitives one decoder layer adds to the graph (2-row armed verify), in tape order."""
import os, sys, re, tempfile, collections, numpy as np, mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or '.') != HERE]; sys.path.insert(0, HERE + '/..'); sys.path.insert(0, HERE)
from omlx.patches.mistral_large5.loading import load
from omlx.patches import qwen35_verify_qmm as Q
mx.set_wired_limit(mx.device_info()['max_recommended_working_set_size'])
model, proc = load(sys.argv[1], load_mtp=True, load_vision=False); lm = model.language_model
lm.configure_mtp(True, 3)
if os.environ.get('OVERLAY', '1') == '1':
    from fastnano import overlay; overlay.install(lm, verbose=False)
ids = np.load(HERE + '/val/gen_story.npy').tolist()
cache = lm.make_cache(); mx.eval(lm(mx.array([ids[:256]]), cache=cache).logits)
ROWS = int(os.environ.get('ROWS', '2'))
streams = mx.random.normal((1, ROWS, 3, 3072)).astype(mx.bfloat16); mx.eval(streams)
Q.set_verify_qmm_armed(True) if hasattr(Q, 'set_verify_qmm_armed') else None
for li in [int(x) for x in os.environ.get('LAYERS', '10,11,38').split(',')]:
    layer = lm.model.layers[li]
    sink = []
    out, _ = layer._forward(streams, None, cache[li], None, sink)
    f = tempfile.mktemp(suffix='.dot'); mx.export_to_dot(f, out); txt = open(f).read(); os.remove(f)
    labels = re.findall(r'label ="([A-Za-z0-9_ ]+)"', txt)
    prims = [l for l in labels if not l.isdigit()]
    view = {'Reshape', 'Slice', 'Squeeze', 'ExpandDims', 'Transpose', 'Flatten', 'Unflatten', 'Split', 'Broadcast', 'StopGradient', 'Depends'}
    real = [p for p in prims if p not in view]
    print(f'layer {li} ({"GDP" if layer.is_linear_attention else "attention"}, {type(layer.mlp).__name__ if layer.mlp is not None else "no FFN"}): {len(prims)} primitives, {len(real)} that may dispatch')
    print('   ' + ' > '.join(real))
    mx.eval(out)
