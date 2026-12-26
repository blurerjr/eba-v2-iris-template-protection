"""Empirical rate of keys whose key-dependent S-boxes contain a collision (S[a] == S[b], a != b):
the weak-key condition used by Vaudenay's (1996) attack on reduced-round Blowfish."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
rng = np.random.default_rng(77); N = 400_000; out = {}
for cid, nbox in ((EBA, 8), (BF, 4)):
    hits = 0; S = np.zeros(nbox * 256, np.uint32)
    for _ in range(N):
        L.get_sboxes(cid, rng.bytes(16), S); T = np.sort(S.reshape(nbox, 256), axis=1)
        hits += bool((T[:, 1:] == T[:, :-1]).any())
    p = nbox * (256 * 255 / 2) / 2**32
    out[NAMES[cid]] = dict(keys=N, weak_keys=hits, observed_rate=hits / N, expected_rate=p, expected_count=p * N, log2_expected=float(np.log2(p)))
    print(NAMES[cid], out[NAMES[cid]], flush=True)
json.dump(out, open(os.path.join(RES, 'weakkeys.json'), 'w'), indent=1)
