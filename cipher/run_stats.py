"""Diffusion / confusion statistics for EBA-v2, Blowfish and AES-128 (same C harness, fixed seeds)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy import stats
assert L.self_test() == 0
out = {}
def binom_gof(d, nbits):
    """chi-square goodness of fit of Hamming distances to Binomial(nbits, 1/2); tail bins pooled to expected >= 5."""
    n = d.size; obs = np.bincount(d, minlength=nbits + 1).astype(float); exp = stats.binom.pmf(np.arange(nbits + 1), nbits, 0.5) * n
    lo = np.argmax(np.cumsum(exp) >= 5); hi = nbits - np.argmax(np.cumsum(exp[::-1]) >= 5)
    o = np.concatenate([[obs[:lo+1].sum()], obs[lo+1:hi], [obs[hi:].sum()]]); e = np.concatenate([[exp[:lo+1].sum()], exp[lo+1:hi], [exp[hi:].sum()]])
    chi2 = ((o - e)**2 / e).sum(); return float(chi2), int(o.size - 1), float(stats.chi2.sf(chi2, o.size - 1))
def summarize(d, nbits):
    chi2, df, p = binom_gof(d, nbits)
    return dict(n=int(d.size), mean_bits=float(d.mean()), mean_pct=float(100 * d.mean() / nbits), sd_bits=float(d.std(ddof=1)), ideal_sd=float(np.sqrt(nbits) / 2),
                min=int(d.min()), max=int(d.max()), gof_chi2=chi2, gof_df=df, gof_p=p)
def sac_summary(counts, n):
    p = counts / n; chi2 = float(((counts - n/2)**2 / (n/4)).sum()); df = counts.size
    rng = np.random.default_rng(0); sim = [np.abs(rng.binomial(n, 0.5, counts.size) / n - 0.5).max() for _ in range(200)]
    return dict(n=int(n), mean=float(p.mean()), min=float(p.min()), max=float(p.max()), max_dev=float(np.abs(p - 0.5).max()),
                h0_maxdev_median=float(np.median(sim)), h0_maxdev_p95=float(np.percentile(sim, 95)), chi2=chi2, df=int(df), chi2_p=float(stats.chi2.sf(chi2, df)))
t0 = time.time()
# 1. plaintext avalanche, key avalanche, key sensitivity
N_PT, N_KEY = 1_000_000, 100_000
for cid in (EBA, BF, AES):
    nb = NBITS[cid]; d = np.zeros(N_PT, np.uint16); L.exp_avalanche_pt(cid, 101, N_PT, 1000, 0, d)
    np.save(os.path.join(RES, f'aval_pt_{cid}.npy'), d); out[f'avalanche_plaintext/{NAMES[cid]}'] = summarize(d, nb)
    d = np.zeros(N_KEY, np.uint16); L.exp_avalanche_key(cid, 202, N_KEY, d)
    np.save(os.path.join(RES, f'aval_key_{cid}.npy'), d); out[f'avalanche_key/{NAMES[cid]}'] = summarize(d, nb)
    d = np.zeros(N_KEY, np.uint16); L.exp_key_sensitivity(cid, 303, N_KEY, d); out[f'key_sensitivity/{NAMES[cid]}'] = summarize(d, nb)
    print(NAMES[cid], 'avalanche done', round(time.time() - t0), 's', flush=True)
# 2. SAC (plaintext and key) + single-bit linear correlations
N_SAC, N_KSAC = 100_000, 10_000
for cid in (EBA, BF, AES):
    nb = NBITS[cid]; c = np.zeros(nb * nb, np.uint32); lin = np.zeros(nb * nb, np.uint32)
    L.exp_sac_pt(cid, 404, N_SAC, 100, 0, c, lin.ctypes.data)
    np.save(os.path.join(RES, f'sac_pt_{cid}.npy'), c.reshape(nb, nb)); out[f'sac_plaintext/{NAMES[cid]}'] = sac_summary(c, N_SAC)
    out[f'linear_single_bit/{NAMES[cid]}'] = sac_summary(lin, N_SAC)
    ck = np.zeros(128 * nb, np.uint32); L.exp_sac_key(cid, 505, N_KSAC, ck)
    np.save(os.path.join(RES, f'sac_key_{cid}.npy'), ck.reshape(128, nb)); out[f'sac_key/{NAMES[cid]}'] = sac_summary(ck, N_KSAC)
    print(NAMES[cid], 'SAC done', round(time.time() - t0), 's', flush=True)
# 3. Bit independence criterion
N_BIC = 20_000
for cid in (EBA, BF, AES):
    nb = NBITS[cid]; sg = np.zeros(nb * nb, np.uint32); pr = np.zeros(nb * nb * nb, np.uint32)
    L.exp_bic(cid, 606, N_BIC, 100, sg, pr); sg = sg.reshape(nb, nb) / N_BIC; pr = pr.reshape(nb, nb, nb) / N_BIC
    iu = np.triu_indices(nb, 1); cors = []
    for i in range(nb):
        pj = sg[i][iu[0]]; pk = sg[i][iu[1]]; cors.append((pr[i][iu] - pj * pk) / np.sqrt(pj * (1 - pj) * pk * (1 - pk)))
    cors = np.abs(np.concatenate(cors)); ntri = cors.size
    out[f'bic/{NAMES[cid]}'] = dict(n=N_BIC, triples=int(ntri), max_abs_corr=float(cors.max()), mean_abs_corr=float(cors.mean()),
                                    h0_expected_max=float(stats.norm.isf(1 / (2 * ntri)) / np.sqrt(N_BIC)), h0_expected_mean=float(np.sqrt(2 / np.pi) / np.sqrt(N_BIC)))
    print(NAMES[cid], 'BIC done', round(time.time() - t0), 's', flush=True)
# 4. diffusion by number of rounds (EBA-v2 and Blowfish)
for cid in (EBA, BF):
    nb = NBITS[cid]
    for r in list(range(1, 9)) + [16]:
        d = np.zeros(200_000, np.uint16); L.exp_avalanche_pt(cid, 707 + r, d.size, 1000, r, d)
        c = np.zeros(nb * nb, np.uint32); L.exp_sac_pt(cid, 808 + r, 20_000, 100, r, c, None)
        s = sac_summary(c, 20_000)
        out[f'rounds/{NAMES[cid]}/{r}'] = dict(avalanche_pct=float(100 * d.mean() / nb), avalanche_sd=float(d.std(ddof=1)), sac_min=s['min'], sac_max=s['max'], sac_max_dev=s['max_dev'],
                                               sac_h0_p95=s['h0_maxdev_p95'], sac_chi2_p=s['chi2_p'])
print('rounds done', round(time.time() - t0), 's', flush=True)
json.dump(out, open(os.path.join(RES, 'stats.json'), 'w'), indent=1)
