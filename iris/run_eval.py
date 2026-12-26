"""Recognition accuracy, protection-scheme checks and stored-data statistics for one dataset.
usage: run_eval.py <V1|Interval> [workers]"""
import sys, os, json, time, hashlib, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, EBA, BF, AES, NAMES, L
import iris, scheme

def metrics(g, i):
    g, i = g[~np.isnan(g)], i[~np.isnan(i)]
    thr = np.unique(np.round(np.concatenate([g, i]), 6))
    gs, is_ = np.sort(g), np.sort(i)
    frr = 1 - np.searchsorted(gs, thr, side='right') / g.size          # genuine distance > threshold
    far = np.searchsorted(is_, thr, side='right') / i.size              # impostor distance <= threshold
    k = np.argmin(np.abs(far - frr)); eer = (far[k] + frr[k]) / 2
    def frr_at(target):
        ok = np.where(far <= target)[0]; return float(frr[ok[-1]]) if ok.size else 1.0
    auc = float(stats.mannwhitneyu(i, g, alternative='greater').statistic / (g.size * i.size))
    return dict(genuine=int(g.size), impostor=int(i.size), genuine_mean=float(g.mean()), genuine_sd=float(g.std(ddof=1)), impostor_mean=float(i.mean()),
                impostor_sd=float(i.std(ddof=1)), dprime=float(abs(g.mean() - i.mean()) / np.sqrt((g.var(ddof=1) + i.var(ddof=1)) / 2)),
                eer=float(eer), eer_threshold=float(thr[k]), frr_at_far_1e3=frr_at(1e-3), frr_at_far_1e4=frr_at(1e-4), auc=auc), (thr, far, frr)

def pw(k): return f'passphrase for record {k:05d}'.encode()
def protect_one(args):
    k, t, m = args; a = time.perf_counter(); rec = scheme.protect(t, m, pw(k)); b = time.perf_counter()
    t2, m2 = scheme.recover(rec, pw(k)); c = time.perf_counter()
    return rec, bool((t2 == t).all() and (m2 == m).all()), b - a, c - b

def bitstats(buf):
    bits = np.unpackbits(np.frombuffer(buf, np.uint8)).astype(np.float64); by = np.frombuffer(buf, np.uint8); h = np.bincount(by, minlength=256)
    p = h / h.sum(); ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum()); chi2 = float(((h - h.sum() / 256)**2 / (h.sum() / 256)).sum())
    return dict(ones_fraction=float(bits.mean()), byte_entropy_bits=ent, adjacent_bit_correlation=float(np.corrcoef(bits[:-1], bits[1:])[0, 1]),
                byte_chi2=chi2, byte_chi2_p=float(stats.chi2.sf(chi2, 255)))

if __name__ == '__main__':
    tag = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    assert L.self_test() == 0
    z = np.load(os.path.join(OUT, f'templates_{tag}.npz')); T, M, meta, eyes, sess = z['templates'], z['masks'], z['meta'], z['eyes'], z['sessions']
    out = dict(dataset=dict(name=tag, images=int(len(T)), eyes=int(np.unique(eyes).size), template_bits=int(T[0].size),
                            mean_valid_fraction=float(meta[:, 6].mean()), min_valid_fraction=float(meta[:, 6].min()),
                            images_below_40pct_valid=int((meta[:, 6] < 0.4).sum()),
                            median_stage_ms=[float(v) for v in 1000 * np.median(z['stage_seconds'], axis=0)]))
    # ---------- A. recognition
    t0 = time.time(); HD = iris.hamming_matrix(T, M, T, M); out['matching_seconds_per_comparison'] = (time.time() - t0) / HD.size
    same = eyes[:, None] == eyes[None, :]; iu = np.triu(np.ones_like(same), 1).astype(bool)
    eye_ids = np.unique(eyes); half = set(eye_ids[: len(eye_ids) // 2])
    in_a = np.array([e in half for e in eyes])
    if tag == 'IrisV1':                                    # enrol session 1, probe session 2 (as in the paper)
        E, P = np.where(sess == 1)[0], np.where(sess == 2)[0]
        sub, gen = HD[np.ix_(E, P)], same[np.ix_(E, P)]
        out['protocol'] = 'enrol session 1 (3 images per eye), probe session 2 (4 images per eye), all probes against all enrolments'
        out['recognition'], roc = metrics(sub[gen], sub[~gen])
        ta, pa = in_a[E][:, None] & in_a[P][None, :], (~in_a[E])[:, None] & (~in_a[P])[None, :]
        tune_g, tune_i, test_g, test_i = sub[gen & ta], sub[~gen & ta], sub[gen & pa], sub[~gen & pa]
    else:                                                  # all pairs of images, each pair once
        out['protocol'] = 'all-vs-all: every pair of images compared once (genuine = same eye, impostor = different eyes)'
        out['recognition'], roc = metrics(HD[iu & same], HD[iu & ~same])
        ta, pa = in_a[:, None] & in_a[None, :], (~in_a)[:, None] & (~in_a)[None, :]
        tune_g, tune_i, test_g, test_i = HD[iu & same & ta], HD[iu & ~same & ta], HD[iu & same & pa], HD[iu & ~same & pa]
    mt, _ = metrics(tune_g, tune_i); th = mt['eer_threshold']
    out['recognition_split'] = dict(threshold_from_first_half_of_eyes=th, tuning_eer=mt['eer'], test_far=float((test_i <= th).mean()),
                                    test_frr=float((test_g > th).mean()), test_genuine=int(test_g.size), test_impostor=int(test_i.size))
    imp = sub[~gen] if tag == 'IrisV1' else HD[iu & ~same]
    np.savez_compressed(os.path.join(OUT, f'scores_{tag}.npz'), thr=roc[0], far=roc[1], frr=roc[2],
                        genuine=(sub[gen] if tag == 'IrisV1' else HD[iu & same]), impostor_sample=np.random.default_rng(0).choice(imp, min(200000, imp.size), replace=False))
    print(tag, 'recognition', {k: round(v, 4) if isinstance(v, float) else v for k, v in out['recognition'].items()}, flush=True)
    print(tag, 'split', out['recognition_split'], flush=True)
    # ---------- B. protection scheme on every template (PBKDF2 with 600,000 iterations, in parallel)
    t0 = time.time(); a = time.perf_counter(); hashlib.pbkdf2_hmac('sha256', b'x', b'0' * 16, scheme.PBKDF2_ITERATIONS, 48)
    print(tag, f'one PBKDF2 derivation ({scheme.PBKDF2_ITERATIONS:,} iterations): {1000 * (time.perf_counter() - a):.0f} ms; protecting {len(T)} records with {workers} threads', flush=True)
    res = [None] * len(T)
    with ThreadPoolExecutor(workers) as ex:              # hashlib and the C cipher release the GIL, so threads run in parallel
        futs = {ex.submit(protect_one, (k, T[k], M[k])): k for k in range(len(T))}
        for n, f in enumerate(futs):
            res[futs[f]] = f.result()
            if (n + 1) % 250 == 0: print(tag, f'  {n + 1}/{len(T)} records protected and recovered, {time.time() - t0:.0f}s', flush=True)
    recs = [r[0] for r in res]
    T2 = np.array([scheme.recover(recs[k], pw(k))[0] for k in range(min(len(T), 300))])   # spot recovery outside the pool too
    HD2 = iris.hamming_matrix(T2, np.array(M[:len(T2)]), T, M)
    wrong = tamper = 0
    for n in range(100):
        try: scheme.recover(recs[n], pw(n) + b'x')
        except scheme.AuthenticationError: wrong += 1
        bad = bytearray(recs[n]); bad[40 + n] ^= 1
        try: scheme.recover(bytes(bad), pw(n))
        except scheme.AuthenticationError: tamper += 1
    out['scheme'] = dict(records=len(recs), record_bytes=len(recs[0]), bit_exact_recovery=int(sum(r[1] for r in res)),
                         wrong_passphrase_rejected=f'{wrong}/100', tampered_record_rejected=f'{tamper}/100',
                         scores_identical_after_recovery=bool(np.array_equal(HD2, HD[:len(T2)], equal_nan=True)),
                         protect_ms_median=float(1000 * np.median([r[2] for r in res])), recover_ms_median=float(1000 * np.median([r[3] for r in res])),
                         wall_seconds=time.time() - t0, workers=workers)
    print(tag, 'scheme', out['scheme'], flush=True)
    # ---------- C. statistics of stored data (fast key derivation: only the cipher output is studied)
    FAST = 1000
    plain = b''.join(scheme.pack(T[k], M[k]) for k in range(len(T))); out['stats_plain'] = bitstats(plain)
    for cid in (EBA, BF, AES):
        ct = b''.join(scheme.protect(T[k], M[k], b'pw%d' % k, cipher=cid, iterations=FAST)[32:-32] for k in range(len(T)))
        out[f'stats_cipher/{NAMES[cid]}'] = bitstats(ct)
    dup_plain = dup_cbc = blocks = 0
    for k in range(len(T)):
        pt = scheme.pack(T[k], M[k]); ct = scheme.protect(T[k], M[k], b'pw', iterations=FAST)[32:-32]
        b1 = [pt[i:i + 16] for i in range(0, 2400, 16)]; b2 = [ct[i:i + 16] for i in range(0, 2400, 16)]
        dup_plain += len(b1) - len(set(b1)); dup_cbc += len(b2) - len(set(b2)); blocks += len(b1)
    out['repeated_blocks'] = dict(blocks=blocks, repeated_plaintext_blocks=dup_plain, repeated_cbc_ciphertext_blocks=dup_cbc)
    d_same, d_wrong = [], []
    for k in range(min(len(T), 300)):
        a = scheme.protect(T[k], M[k], b'pw', iterations=FAST)[32:-32]; b = scheme.protect(T[k], M[k], b'pw', iterations=FAST)[32:-32]
        d_same.append(np.unpackbits(np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)).mean())
        rec = scheme.protect(T[k], M[k], b'pw', iterations=FAST); t2, _ = scheme.recover(rec, b'pW', iterations=FAST, check_tag=False); d_wrong.append((t2 != T[k]).mean())
    out['renewability'] = dict(pairs=len(d_same), mean_fraction_bits_differ=float(np.mean(d_same)), sd=float(np.std(d_same, ddof=1)))
    out['wrong_key_without_tag'] = dict(trials=len(d_wrong), mean_fraction_template_bits_wrong=float(np.mean(d_wrong)), sd=float(np.std(d_wrong, ddof=1)))
    for k in ('stats_plain', 'stats_cipher/EBA-v2', 'repeated_blocks', 'renewability', 'wrong_key_without_tag'): print(tag, k, out[k], flush=True)
    json.dump(out, open(os.path.join(OUT, f'iris_{tag}.json'), 'w'), indent=1)
