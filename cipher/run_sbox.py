"""Properties of the key-dependent S-boxes (8 -> 32 bit) of EBA-v2 and Blowfish over random keys."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
def fwht(a):                       # fast Walsh-Hadamard transform along the last axis (length 256)
    a = a.copy(); h = 1
    while h < 256:
        a = a.reshape(a.shape[:-1] + (256 // (2*h), 2, h)); x = a[..., 0, :] + a[..., 1, :]; y = a[..., 0, :] - a[..., 1, :]
        a = np.stack([x, y], axis=-2).reshape(a.shape[:-3] + (256,)); h *= 2
    return a
rng = np.random.default_rng(2026); NKEYS = 1000; out = {}
xs = np.arange(256)
for cid, nbox in ((EBA, 8), (BF, 4)):
    nl_coord, nl_mask, du, coll_keys, coll_total = [], [], [], 0, 0
    for t in range(NKEYS):
        key = rng.bytes(16); S = np.zeros(nbox * 256, np.uint32); L.get_sboxes(cid, key, S); S = S.reshape(nbox, 256)
        bits = ((S[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1).astype(np.int32)          # box, x, bit
        W = fwht(1 - 2 * bits.transpose(0, 2, 1))                                              # box, bit, 256
        nl_coord.append(128 - np.abs(W).max(axis=-1) // 2)
        if t < 100:                                                                            # random non-trivial output masks
            masks = rng.integers(1, 2**32, size=200, dtype=np.uint64).astype(np.uint32)
            par = S[:, :, None] & masks[None, None, :]
            par ^= par >> 16; par ^= par >> 8; par ^= par >> 4; par ^= par >> 2; par ^= par >> 1; par &= 1
            Wm = fwht(1 - 2 * par.astype(np.int32).transpose(0, 2, 1)); nl_mask.append(128 - np.abs(Wm).max(axis=-1) // 2)
        c = 0
        for b in range(nbox):
            c += 256 - np.unique(S[b]).size
            if t < 200:                                                                        # differential uniformity of the 8->32 map
                D = S[b][None, :] ^ S[b][xs[None, :] ^ np.arange(1, 256)[:, None]]             # rows: input difference a
                Ds = np.sort(D, axis=1); run = np.ones_like(Ds, dtype=np.int32)
                for j in range(1, 256): run[:, j] = np.where(Ds[:, j] == Ds[:, j-1], run[:, j-1] + 1, 1)
                du.append(int(run.max()))
        coll_total += c; coll_keys += (c > 0)
    nl_coord = np.array(nl_coord).ravel(); nl_mask = np.array(nl_mask).ravel(); du = np.array(du)
    out[NAMES[cid]] = dict(keys=NKEYS, boxes=nbox, coord_functions=int(nl_coord.size), nl_coord_min=int(nl_coord.min()), nl_coord_mean=float(nl_coord.mean()), nl_coord_max=int(nl_coord.max()),
        nl_coord_hist={int(k): int(v) for k, v in zip(*np.unique(nl_coord, return_counts=True))},
        mask_functions=int(nl_mask.size), nl_mask_min=int(nl_mask.min()), nl_mask_mean=float(nl_mask.mean()), nl_mask_max=int(nl_mask.max()),
        du_boxes=int(du.size), du_hist={int(k): int(v) for k, v in zip(*np.unique(du, return_counts=True))},
        keys_with_sbox_collision=int(coll_keys), collisions_total=int(coll_total), theory_collision_prob_per_key=float(nbox * (256*255/2) / 2**32))
    print(NAMES[cid], {k: v for k, v in out[NAMES[cid]].items() if 'hist' not in k or k == 'du_hist'}, flush=True)
# reference: uniformly random 8-bit Boolean functions
ref = 128 - np.abs(fwht(1 - 2 * rng.integers(0, 2, size=(200000, 256)).astype(np.int32))).max(axis=-1) // 2
out['random_reference'] = dict(functions=int(ref.size), nl_min=int(ref.min()), nl_mean=float(ref.mean()), nl_max=int(ref.max()))
print('random Boolean functions:', out['random_reference'])
json.dump(out, open(os.path.join(RES, 'sbox.json'), 'w'), indent=1)
