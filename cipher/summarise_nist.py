"""Second-level NIST analysis: for each of the 188 statistics, the proportion of sequences with P >= 0.01 must reach
(1 - a) - 3*sqrt(a(1-a)/m) and the P-values must be uniform (chi-square over 10 bins, P_T >= 0.0001)."""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES; import nist
rows = []
for f in sorted(glob.glob(os.path.join(RES, 'nist_*.npz'))):
    z = np.load(f, allow_pickle=True); pv, names = z['pvalues'], z['names']
    ok, fails, groups = 0, [], {}
    for c in range(pv.shape[1]):
        m, prop, need, pT = nist.second_level(pv[:, c]); good = (m > 0) and (prop >= need) and (pT >= 1e-4); ok += good
        g = groups.setdefault(str(names[c]), dict(stats=0, passed=0, min_prop=1.0, min_pT=1.0)); g['stats'] += 1; g['passed'] += int(good)
        g['min_prop'] = min(g['min_prop'], prop); g['min_pT'] = min(g['min_pT'], pT)
        if not good: fails.append(dict(test=str(names[c]), column=c, m=m, proportion=prop, required=need, uniformity_p=pT))
    rows.append(dict(cipher=str(z['cipher']), type=str(z['type']), rounds=int(z['rounds']), sequences=int(pv.shape[0]), passed=int(ok), total=int(pv.shape[1]),
                     overall_pass_rate_of_pvalues=float((pv[~np.isnan(pv)] >= 0.01).mean()), excursion_sequences=int((~np.isnan(pv[:, -30])).sum()), fails=fails, groups=groups))
json.dump(rows, open(os.path.join(RES, 'nist_summary.json'), 'w'), indent=1)
for r in rows:
    tag = f"{r['cipher']:9s} {r['type']:22s} rounds={'full' if r['rounds'] == 0 else r['rounds']}"
    print(f"{tag:48s} n={r['sequences']:3d}  statistics passed {r['passed']:3d}/{r['total']}  P>=0.01 share {100*r['overall_pass_rate_of_pvalues']:.2f}%  failed: " +
          ('; '.join(f"{x['test'].split(' (')[0]} (prop {x['proportion']:.3f} vs {x['required']:.3f}, P_T {x['uniformity_p']:.4f})" for x in r['fails'][:3]) or '-') + (' ...' if len(r['fails']) > 3 else ''))
