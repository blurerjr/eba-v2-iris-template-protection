"""Bloom-filter layer (bloom.py) under EBA-v2: accuracy, unlinkability and the protection scheme, for one dataset.
usage: run_bloom.py <IrisV1|IrisInterval> [workers]

Scheme: passphrase -> PBKDF2-HMAC-SHA256 (16-byte salt) -> 64 bytes = EBA-v2 key (16) || MAC key (32) || transform key (16).
Stored record = salt (16) || IV (16) || EBA-v2-CBC(keyed Bloom-filter template, 30,720 bytes) || HMAC-SHA256 tag (32).
At verification the probe is transformed with the same transform key and compared with the decrypted reference
filters; the iris code of the reference is never reconstructed."""
import sys, os, json, time, hmac, hashlib, ctypes, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, L, EBA
import bloom, iris
from run_eval import metrics

ITER = 600_000
class AuthenticationError(Exception): pass
def keys(pw, salt, it): k = hashlib.pbkdf2_hmac('sha256', pw, salt, it, 64); return k[:16], k[16:48], k[48:]
def cbc(data, key, iv, enc=True):
    out = ctypes.create_string_buffer(len(data)); (L.cbc_encrypt if enc else L.cbc_decrypt)(EBA, key, iv, data, out, len(data)); return out.raw
def protect(T, M, pw, it=ITER):
    salt, iv = os.urandom(16), os.urandom(16); ek, mk, bk = keys(pw, salt, it)
    body = salt + iv + cbc(bloom.pack(bloom.transform(T, M, bk)[0]), ek, iv)
    return body + hmac.new(mk, body, hashlib.sha256).digest()
def open_record(rec, pw, it=ITER):
    salt, iv, ct, tag = rec[:16], rec[16:32], rec[32:-32], rec[-32:]; ek, mk, bk = keys(pw, salt, it)
    if not hmac.compare_digest(tag, hmac.new(mk, rec[:-32], hashlib.sha256).digest()): raise AuthenticationError
    return bloom.unpack(cbc(ct, ek, iv, enc=False)), bk
def verify(rec, pw, Tp, Mp, it=ITER):
    ref, bk = open_record(rec, pw, it); probe = bloom.transform(Tp, Mp, bk)[0]
    return float(bloom.dissimilarity(ref[None], probe[None])[0, 0])
def pw(k): return f'passphrase for record {k:05d}'.encode()

if __name__ == '__main__':
    tag = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    assert L.self_test() == 0
    z = np.load(os.path.join(OUT, f'templates_{tag}.npz')); T, M, eyes, sess = z['templates'], z['masks'], z['eyes'], z['sessions']
    n = len(T); out = dict(dataset=tag, images=n, eyes=int(np.unique(eyes).size),
                           parameters=dict(word_bits=bloom.W, block_width=bloom.BL, block_step=bloom.STRIDE, codes=len(bloom.GROUPS),
                                           blocks=bloom.K, filter_bits=bloom.SIZE, template_bytes=bloom.TEMPLATE_BYTES, rows=[list(g) for g in bloom.GROUPS]))
    same = eyes[:, None] == eyes[None, :]; iu = np.triu(np.ones((n, n), bool), 1)
    # ---------- 0. consistency with the first run: unprotected genuine distances
    t0 = time.time(); gd = []
    for e in np.unique(eyes):
        ix = np.where(eyes == e)[0]; H = iris.hamming_matrix(T[ix], M[ix], T[ix], M[ix]); gd.append(H[np.triu_indices(len(ix), 1)])
    gd = np.concatenate(gd); out['check_unprotected_genuine_mean_all_pairs'] = float(np.nanmean(gd))
    print(tag, f'unprotected genuine mean (all same-eye pairs) {np.nanmean(gd):.6f}  [{time.time() - t0:.0f}s]', flush=True)
    # ---------- A. recognition with Bloom-filter templates (same protocol as the unprotected system)
    t0 = time.time(); U = bloom.transform_packed(T, M); tt = (time.time() - t0) / n
    t0 = time.time(); D = bloom.dissimilarity_packed(U, U, workers); tc = (time.time() - t0) / D.size * workers
    out['set_bits_per_block_mean'] = float(bloom.counts(U).mean()); out['empty_block_fraction'] = float((bloom.counts(U) == 0).mean())
    eye_ids = np.unique(eyes); half = set(eye_ids[: len(eye_ids) // 2]); in_a = np.array([e in half for e in eyes])
    if tag == 'IrisV1':
        E, P = np.where(sess == 1)[0], np.where(sess == 2)[0]; sub, gen = D[np.ix_(E, P)], same[np.ix_(E, P)]
        out['recognition'], roc = metrics(sub[gen], sub[~gen]); g_all, i_all = sub[gen], sub[~gen]
        ta, pa = in_a[E][:, None] & in_a[P][None, :], (~in_a[E])[:, None] & (~in_a[P])[None, :]
        tune_g, tune_i, test_g, test_i = sub[gen & ta], sub[~gen & ta], sub[gen & pa], sub[~gen & pa]
    else:
        out['recognition'], roc = metrics(D[iu & same], D[iu & ~same]); g_all, i_all = D[iu & same], D[iu & ~same]
        ta, pa = in_a[:, None] & in_a[None, :], (~in_a)[:, None] & (~in_a)[None, :]
        tune_g, tune_i, test_g, test_i = D[iu & same & ta], D[iu & ~same & ta], D[iu & same & pa], D[iu & ~same & pa]
    mt, _ = metrics(tune_g, tune_i); th = mt['eer_threshold']
    out['recognition_split'] = dict(threshold_from_first_half_of_eyes=th, test_far=float((test_i <= th).mean()), test_frr=float((test_g > th).mean()))
    print(tag, 'Bloom-filter recognition', {k: round(v, 4) if isinstance(v, float) else v for k, v in out['recognition'].items()}, out['recognition_split'], flush=True)
    # ---------- B. unlinkability: every image under its own random transform key
    rng = np.random.default_rng(2026); kk = [rng.bytes(16) for _ in range(n)]
    t0 = time.time(); KP = np.concatenate([bloom.transform_packed(T[i:i + 1], M[i:i + 1], kk[i]) for i in range(n)]); tk = (time.time() - t0) / n
    DK = bloom.dissimilarity_packed(KP, KP, workers); CNT = bloom.counts(KP); DC = bloom.count_distance(CNT, CNT)
    mated, nonmated = iu & same, iu & ~same
    ul = {}; samples = {}
    for name, S in (('unkeyed_filters_reference', D), ('different_keys_filter_comparison', DK), ('different_keys_set_bit_count_attack', DC)):
        ds, curve = bloom.dsys(S[mated], S[nonmated]); ul[name] = dict(dsys=ds, mated_mean=float(np.nanmean(S[mated])), nonmated_mean=float(np.nanmean(S[nonmated])))
        samples[name] = (S[mated], S[nonmated], curve)
    # stored records: fractional Hamming distance between the encrypted bodies of two records (a subset of the eyes)
    order = np.random.default_rng(5).permutation(eye_ids); chosen, cnt = [], 0
    for e in order:
        chosen.append(e); cnt += int((eyes == e).sum())
        if cnt >= 300: break
    sel = np.where(np.isin(eyes, chosen))[0]
    recs = [protect(T[i:i + 1], M[i:i + 1], pw(i), 1000)[32:-32] for i in sel]
    R = np.array([np.frombuffer(r, np.uint8) for r in recs]).view(np.uint64); nbits = R.shape[1] * 64
    HR = np.array([np.bitwise_count(R[a] ^ R).sum(-1) / nbits for a in range(len(sel))])
    su = np.triu(np.ones((len(sel), len(sel)), bool), 1); ss = eyes[sel][:, None] == eyes[sel][None, :]
    ds, curve = bloom.dsys(HR[su & ss], HR[su & ~ss]); ul['stored_records_ciphertext'] = dict(dsys=ds, records=int(len(sel)), mated_mean=float(HR[su & ss].mean()), nonmated_mean=float(HR[su & ~ss].mean()))
    samples['stored_records_ciphertext'] = (HR[su & ss], HR[su & ~ss], curve)
    out['unlinkability'] = ul
    print(tag, 'unlinkability', json.dumps(ul), flush=True)
    # ---------- C. protection scheme
    t0 = time.time(); a = time.perf_counter(); keys(b'x', b'0' * 16, ITER); kd_ms = 1000 * (time.perf_counter() - a)
    FAST = 1000; ok = 0; same_score = 0; checked = 0; recs_all = []
    for i in range(n):
        r = protect(T[i:i + 1], M[i:i + 1], pw(i), FAST); recs_all.append(r)
        ref, bk = open_record(r, pw(i), FAST); ok += bool(np.array_equal(ref, bloom.transform(T[i:i + 1], M[i:i + 1], bk)[0]))
    for c in range(300):                                     # claims: probe j against record i, genuine and impostor
        i, j = rng.integers(0, n, 2)
        if c % 2 == 0:
            cand = np.where((eyes == eyes[i]) & (np.arange(n) != i))[0]; j = cand[rng.integers(0, len(cand))] if len(cand) else j
        s = verify(recs_all[i], pw(i), T[j:j + 1], M[j:j + 1], FAST); same_score += bool(np.isclose(s, D[i, j], equal_nan=True)); checked += 1
    wrong = tamper = 0
    for i in range(100):
        try: open_record(recs_all[i], pw(i) + b'x', FAST)
        except AuthenticationError: wrong += 1
        bad = bytearray(recs_all[i]); bad[40 + i] ^= 1
        try: open_record(bytes(bad), pw(i), FAST)
        except AuthenticationError: tamper += 1
    tp, tv = [], []
    for i in range(10):
        a = time.perf_counter(); r = protect(T[i:i + 1], M[i:i + 1], pw(i)); b = time.perf_counter(); verify(r, pw(i), T[i:i + 1], M[i:i + 1]); c = time.perf_counter()
        tp.append(b - a); tv.append(c - b)
    out['scheme'] = dict(records=n, record_bytes=len(recs_all[0]), bit_exact_filters_after_decryption=int(ok), claims_checked=checked,
                         scores_equal_to_unkeyed_filters=int(same_score), wrong_passphrase_rejected=f'{wrong}/100', tampered_record_rejected=f'{tamper}/100',
                         bulk_check_pbkdf2_iterations=FAST, pbkdf2_600k_ms=kd_ms, protect_ms_median_600k=float(1000 * np.median(tp)),
                         verify_ms_median_600k=float(1000 * np.median(tv)))
    out['timing'] = dict(unkeyed_transform_ms=1000 * tt, keyed_transform_ms=1000 * tk, comparison_us=1e6 * tc)
    print(tag, 'scheme', out['scheme'], out['timing'], f'[{time.time() - t0:.0f}s]', flush=True)
    json.dump(out, open(os.path.join(OUT, f'bloom_{tag}.json'), 'w'), indent=1)
    sub_ = lambda x, k=200_000: np.random.default_rng(1).choice(x[~np.isnan(x)], min(k, int((~np.isnan(x)).sum())), replace=False)
    np.savez_compressed(os.path.join(OUT, f'bloom_scores_{tag}.npz'), thr=roc[0], far=roc[1], frr=roc[2], genuine=g_all, impostor_sample=sub_(i_all),
                        **{f'{k}_mated': sub_(v[0]) for k, v in samples.items()}, **{f'{k}_nonmated': sub_(v[1]) for k, v in samples.items()},
                        **{f'{k}_grid': v[2][0] for k, v in samples.items()}, **{f'{k}_pm': v[2][1] for k, v in samples.items()},
                        **{f'{k}_pn': v[2][2] for k, v in samples.items()}, **{f'{k}_D': v[2][3] for k, v in samples.items()})
