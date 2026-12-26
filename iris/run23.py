"""The re-arrangement of Gomez-Barrero et al. (2016) on our iris codes, for chosen group sizes B (disjoint blocks of 8 positions).
usage: run23.py <templates.npz> <IrisV1|IrisInterval> <out.json> <B> [<B> ...]
Recognition: one application key for all templates, the paper's protocol.  Unlinkability: every image under its own key;
D<->sys for (i) DS between filters under different keys and (ii) the set-bit-count attack."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bloom, bloom23
from run_eval import metrics
tpl, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]; Bs = [int(b) for b in sys.argv[4:]]
z = np.load(tpl); T, M, eyes, sess = z['templates'], z['masks'], z['eyes'], z['sessions']; n = len(T)
same = eyes[:, None] == eyes[None, :]; iu = np.triu(np.ones((n, n), bool), 1)
def packed(key, B, idx=None, chunk=128):
    idx = np.arange(n) if idx is None else idx; parts = []
    for a in range(0, len(idx), chunk):
        s = idx[a:a + chunk]; parts.append(bloom._pk(bloom23.transform23(T[s], M[s], key, B)))
    return np.concatenate(parts)
res = json.load(open(out)) if os.path.exists(out) else []
for B in Bs:
    t0 = time.time(); U = packed(bytes(range(16)), B); D = bloom.dissimilarity_packed(U, U, 2)
    if tag == 'IrisV1':
        E, P = np.where(sess == 1)[0], np.where(sess == 2)[0]; sub, gen = D[np.ix_(E, P)], same[np.ix_(E, P)]; rec, _ = metrics(sub[gen], sub[~gen])
    else:
        rec, _ = metrics(D[iu & same], D[iu & ~same])
    rng = np.random.default_rng(2026); keys = [rng.bytes(16) for _ in range(n)]
    KP = np.concatenate([bloom._pk(bloom23.transform23(T[i:i + 1], M[i:i + 1], keys[i], B)) for i in range(n)])
    DK = bloom.dissimilarity_packed(KP, KP, 2); C = bloom.counts(KP); DC = bloom.count_distance(C, C)
    r = dict(dataset=tag, B=B, seg=8, block=8, stride=8, eer=rec['eer'], dprime=rec['dprime'], frr_at_far_1e3=rec['frr_at_far_1e3'],
             frr_at_far_1e4=rec['frr_at_far_1e4'], genuine=rec['genuine'], impostor=rec['impostor'],
             dsys_filters=bloom.dsys(DK[iu & same], DK[iu & ~same])[0], dsys_count=bloom.dsys(DC[iu & same], DC[iu & ~same])[0],
             set_bits_per_block=float(C.mean()), seconds=time.time() - t0)
    res = [x for x in res if not (x['dataset'] == tag and x['B'] == B)] + [r]; json.dump(res, open(out, 'w'), indent=1)
    print(tag, 'B =', B, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
