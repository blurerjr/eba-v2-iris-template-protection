"""Replication of the NIST SP 800-22 key-avalanche data sets with fresh seeds (300 new sequences per cipher).
The first study used seeds 1,000,000*(1+cipher) + 20,000 + s for s = 0..299; this run uses s = 500,000..500,299.
usage: run_nist_check.py [workers]"""
import sys, os, json, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, L, EBA, BF, AES, NAMES, stream_bits
import nist
WIDTH = {'Non-overlapping templates (m=9)': 148, 'Cumulative sums': 2, 'Serial (m=16)': 2, 'Random excursions': 8, 'Random excursions variant': 18}
def one(args):
    cid, s = args; r = nist.battery(stream_bits(cid, 2, 0, 1_000_000 * (1 + cid) + 10_000 * 2 + 500_000 + s))
    row = np.full(188, np.nan); names = []; col = 0
    for k, v in r.items():
        w = WIDTH.get(k, 1); names += [k] * w
        if v is not None: row[col:col + w] = v
        col += w
    return cid, s, row, names
if __name__ == '__main__':
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count(); NSEQ = 300
    rows, total = nist.validate(); print('validation against the NIST reference P-values for e:', all(r[3] for r in rows), total, 'P-values per sequence', flush=True)
    jobs = [(c, s) for c in (EBA, BF, AES) for s in range(NSEQ)]; pv = {c: np.full((NSEQ, 188), np.nan) for c in (EBA, BF, AES)}; names = None
    t0 = time.time()
    with Pool(workers) as p:
        for k, (cid, s, row, nm) in enumerate(p.imap_unordered(one, jobs, chunksize=2)):
            pv[cid][s] = row; names = nm
            if (k + 1) % 60 == 0: print(f'{k + 1}/{len(jobs)} sequences, {time.time() - t0:.0f}s', flush=True)
    res = {}
    for c in (EBA, BF, AES):
        fails = []
        for j in range(188):
            m, prop, need, pT = nist.second_level(pv[c][:, j])
            if not ((m > 0) and (prop >= need) and (pT >= 1e-4)): fails.append(dict(test=names[j], column=j, m=int(m), proportion=prop, required=need, uniformity_p=pT))
        res[NAMES[c]] = dict(sequences=NSEQ, passed=188 - len(fails), total=188, share_p_ge_001=float((pv[c][~np.isnan(pv[c])] >= 0.01).mean()), fails=fails)
        np.savez_compressed(os.path.join(OUT, f'nist_check_{NAMES[c].replace("-", "")}.npz'), pvalues=pv[c], names=np.array(names))
        print(NAMES[c], 'key avalanche, fresh seeds:', res[NAMES[c]]['passed'], 'of 188;', [(f['test'], f['column'], round(f['proportion'], 3)) for f in fails], flush=True)
    json.dump(dict(data_type='Key avalanche', seed_offset=500_000, results=res, seconds=time.time() - t0), open(os.path.join(OUT, 'nist_check.json'), 'w'), indent=1)
