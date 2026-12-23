# Count exact-zero structure in MXFP4 routed experts of the official checkpoint (lossless compaction potential).
import json, struct, sys, numpy as np, glob, re, mmap, os
D = os.path.expanduser('~/models/mistral-5-nano/official')
idx = {}
for f in sorted(glob.glob(D + '/consolidated-*.safetensors')):
    fh = open(f, 'rb'); n = struct.unpack('<Q', fh.read(8))[0]; h = json.loads(fh.read(n)); h.pop('__metadata__', None)
    mm = np.memmap(f, dtype=np.uint8, mode='r', offset=8 + n)
    for k, v in h.items(): idx[k] = (mm, v)
def get(k):
    mm, v = idx[k]; a, b = v['data_offsets']; return np.asarray(mm[a:b]).reshape(v['shape'])
layers = sorted({int(m.group(1)) for k in idx if (m := re.match(r'layers\.(\d+)\.experts\.0\.w1\.weight$', k))})
print('moe sublayers:', layers)
def nib(a):  # (rows, nbytes) -> (rows, 2*nbytes) nibbles, low nibble first
    lo = a & 15; hi = a >> 4
    return np.stack([lo, hi], -1).reshape(a.shape[0], -1)
tot = {}
for L in (layers[0], layers[len(layers)//2], layers[-1]) if len(sys.argv) < 2 else [int(x) for x in sys.argv[1:]]:
    z1r = z2c = dead = zel1 = zel2 = 0; n = 0; hist = np.zeros(16, np.int64); sc1 = []; live_hidden = []
    for e in range(512):
        w1 = nib(get(f'layers.{L}.experts.{e}.w1.weight'))   # (4096, 768) codes
        w2 = nib(get(f'layers.{L}.experts.{e}.w2.weight'))   # (768, 4096) codes
        m1 = (w1 & 7) != 0; m2 = (w2 & 7) != 0              # nonzero magnitude
        r1 = m1.any(1)          # hidden unit has any nonzero input weight
        c2 = m2.any(0)          # hidden unit has any nonzero output weight
        z1r += (~r1).sum(); z2c += (~c2).sum(); dead += (~(r1 & c2)).sum(); live_hidden.append(int((r1 & c2).sum()))
        zel1 += (~m1).sum(); zel2 += (~m2).sum(); n += 1
        if e < 8: hist += np.bincount(w1.ravel(), minlength=16)
    print(f'layer {L}: zero w1 rows {z1r/n:.1f}/4096, zero w2 cols {z2c/n:.1f}/4096, dead hidden {dead/n:.1f}/4096 '
          f'({100*dead/n/4096:.1f}%), zero elems w1 {100*zel1/n/4096/768:.1f}% w2 {100*zel2/n/4096/768:.1f}%, '
          f'live hidden min/med/max {min(live_hidden)}/{int(np.median(live_hidden))}/{max(live_hidden)}')
    print('   w1 code hist (first 8 experts):', (hist / hist.sum()).round(3).tolist())
