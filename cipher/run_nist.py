"""NIST SP 800-22 on cipher output streams.  usage: run_nist.py <worker> <nworkers> [nseq]
Each dataset = nseq sequences of 10^6 bits; all 188 P-values of every sequence are saved."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *; import nist
TYPES = {0: 'CTR keystream', 1: 'Plaintext avalanche', 2: 'Key avalanche', 3: 'Low-density plaintext', 4: 'CBC chaining'}
jobs = [(cid, typ, 0) for typ in range(5) for cid in (EBA, BF, AES)] + [(EBA, 0, r) for r in (1, 2, 3, 4, 5)] + [(BF, 0, r) for r in (1, 2, 3, 4, 5)]
w, nw = int(sys.argv[1]), int(sys.argv[2]); nseq = int(sys.argv[3]) if len(sys.argv) > 3 else 300
assert L.self_test() == 0
for ji, (cid, typ, rounds) in enumerate(jobs):
    if ji % nw != w: continue
    tag = f"nist_{NAMES[cid].replace('-', '')}_t{typ}_r{rounds}"
    out = os.path.join(RES, tag + '.npz')
    if os.path.exists(out): continue
    n = nseq if rounds == 0 else 100
    pv = np.full((n, 188), np.nan); names = None; t0 = time.time()
    for s in range(n):
        seed = 1_000_000 * (1 + cid) + 10_000 * typ + 1_000 * rounds + s       # documented, reproducible seeds
        r = nist.battery(stream_bits(cid, typ, rounds, seed))
        if names is None: names = [k for k, v in r.items() for _ in range({'Non-overlapping templates (m=9)': 148, 'Cumulative sums': 2, 'Serial (m=16)': 2, 'Random excursions': 8, 'Random excursions variant': 18}.get(k, 1))]
        col = 0
        for k, v in r.items():
            width = {'Non-overlapping templates (m=9)': 148, 'Cumulative sums': 2, 'Serial (m=16)': 2, 'Random excursions': 8, 'Random excursions variant': 18}.get(k, 1)
            if v is not None: pv[s, col:col+width] = v
            col += width
    np.savez_compressed(out, pvalues=pv, names=np.array(names), cipher=NAMES[cid], type=TYPES[typ], rounds=rounds)
    print(f'{tag}: {n} sequences in {time.time()-t0:.0f}s', flush=True)
