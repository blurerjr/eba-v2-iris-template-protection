"""
NIST SP 800-22 rev.1a battery (all 15 tests, 188 P-values per sequence with the default
parameters of the NIST suite: block frequency M=128, templates m=9, serial m=16,
approximate entropy m=10, linear complexity M=500).

Ten tests are computed by the `sp80022suite` package (a Python binding of the NIST
reference C code).  The tests for which that binding exposes only one of several P-values
(non-overlapping templates, serial, cumulative sums, random excursions and its variant) are
implemented here directly from the SP 800-22 rev.1a definitions and are validated against
the published reference P-values for the binary expansion of e (see validate()).
"""
import numpy as np
from scipy.special import gammaincc, erfc
from scipy.stats import norm
import sp80022suite as sts

def _windows(bits, m, wrap=True):
    n = bits.size
    ext = np.concatenate([bits, bits[:m-1]]) if wrap else bits
    cnt = n if wrap else n - m + 1
    v = np.zeros(cnt, dtype=np.int32)
    for k in range(m):
        v = (v << 1) | ext[k:k+cnt]
    return v

def aperiodic_templates(m=9):
    out = []
    for w in range(1 << m):
        s = format(w, f'0{m}b')
        if all(s[:k] != s[m-k:] for k in range(1, m)):
            out.append(w)
    return out
TEMPLATES9 = aperiodic_templates(9)
assert len(TEMPLATES9) == 148

def non_overlapping(bits, m=9, N=8):
    n = bits.size; M = n // N
    mu = (M - m + 1) / 2**m
    var = M * (1 / 2**m - (2*m - 1) / 2**(2*m))
    counts = np.zeros((N, 1 << m))
    for j in range(N):
        v = _windows(bits[j*M:(j+1)*M], m, wrap=False)
        counts[j] = np.bincount(v, minlength=1 << m)
    W = counts[:, TEMPLATES9]                      # aperiodic templates cannot overlap themselves
    chi2 = ((W - mu)**2 / var).sum(axis=0)
    return list(gammaincc(N / 2, chi2 / 2))

def serial(bits, m=16):
    n = bits.size
    def psi2(mm):
        if mm <= 0: return 0.0
        v = np.bincount(_windows(bits, mm), minlength=1 << mm).astype(np.float64)
        return (2**mm / n) * (v**2).sum() - n
    p0, p1, p2 = psi2(m), psi2(m-1), psi2(m-2)
    d1, d2 = p0 - p1, p0 - 2*p1 + p2
    return [float(gammaincc(2**(m-2), d1 / 2)), float(gammaincc(2**(m-3), d2 / 2))]

def _tdiv(a, b):                                   # C integer division (truncation toward zero)
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q

def cumulative_sums(bits):
    n = bits.size; x = 2 * bits.astype(np.int64) - 1; out = []
    for seq in (x, x[::-1]):
        z = int(np.abs(np.cumsum(seq)).max()); sq = np.sqrt(n)
        s1 = sum(norm.cdf((4*k + 1) * z / sq) - norm.cdf((4*k - 1) * z / sq) for k in range(_tdiv(_tdiv(-n, z) + 1, 4), _tdiv(_tdiv(n, z) - 1, 4) + 1))
        s2 = sum(norm.cdf((4*k + 3) * z / sq) - norm.cdf((4*k + 1) * z / sq) for k in range(_tdiv(_tdiv(-n, z) - 3, 4), _tdiv(_tdiv(n, z) - 1, 4) + 1))
        out.append(float(1.0 - s1 + s2))
    return out

def random_excursions(bits):
    """returns (8 P-values, 18 P-values) or (None, None) when the number of cycles J < 500"""
    n = bits.size; S = np.cumsum(2 * bits.astype(np.int64) - 1)
    zero = (S == 0); J = int(zero.sum()) + (0 if S[-1] == 0 else 1)
    if J < max(0.005 * np.sqrt(n), 500): return None, None
    cid = np.concatenate([[0], np.cumsum(zero)[:-1]])
    p_re = []
    for x in (-4, -3, -2, -1, 1, 2, 3, 4):
        visits = np.bincount(cid[S == x], minlength=J)[:J]
        nu = np.bincount(np.minimum(visits, 5), minlength=6).astype(np.float64)
        a = abs(x); pi = [1 - 1/(2*a)] + [(1/(4*a*a)) * (1 - 1/(2*a))**(k-1) for k in range(1, 5)] + [(1/(2*a)) * (1 - 1/(2*a))**4]
        chi2 = sum((nu[k] - J*pi[k])**2 / (J*pi[k]) for k in range(6))
        p_re.append(float(gammaincc(2.5, chi2 / 2)))
    p_var = []
    for x in list(range(-9, 0)) + list(range(1, 10)):
        xi = int((S == x).sum())
        p_var.append(float(erfc(abs(xi - J) / np.sqrt(2.0 * J * (4.0*abs(x) - 2.0)))))
    return p_re, p_var

def battery(bits):
    """bits: numpy uint8 array of 0/1.  Returns an ordered dict name -> list of P-values (188 in total)."""
    b = np.ascontiguousarray(bits, dtype=np.uint8)
    re, rev = random_excursions(b)
    return {
        'Frequency (monobit)':        [sts.frequency(b)],
        'Block frequency (M=128)':    [sts.block_frequency(128, b)],
        'Cumulative sums':            cumulative_sums(b),
        'Runs':                       [sts.runs(b)],
        'Longest run of ones':        [sts.longest_run_of_ones(b)],
        'Binary matrix rank':         [sts.rank(b)],
        'Discrete Fourier transform': [sts.discrete_fourier_transform(b)],
        'Non-overlapping templates (m=9)': non_overlapping(b),
        'Overlapping templates (m=9)':     [sts.overlapping_template_matchings(9, b)],
        "Maurer's universal":         [sts.universal(b)],
        'Approximate entropy (m=10)': [sts.approximate_entropy(10, b)],
        'Random excursions':          re,
        'Random excursions variant':  rev,
        'Serial (m=16)':              serial(b),
        'Linear complexity (M=500)':  [sts.linear_complexity(500, b)],
    }

def second_level(pv, alpha=0.01):
    """pv: array (sequences x 1) of P-values for one statistic (NaN = not applicable).
    Returns (m, proportion passing, required minimum proportion, uniformity P-value_T)."""
    p = pv[~np.isnan(pv)]; m = p.size
    if m == 0: return 0, np.nan, np.nan, np.nan
    prop = float((p >= alpha).mean()); need = (1 - alpha) - 3 * np.sqrt(alpha * (1 - alpha) / m)
    hist = np.histogram(p, bins=10, range=(0, 1))[0]; chi2 = ((hist - m/10)**2 / (m/10)).sum()
    return m, prop, float(need), float(gammaincc(4.5, chi2 / 2))

def validate():
    """Reproduce the SP 800-22 rev.1a Appendix B reference P-values for the first 10^6 binary digits of e."""
    import mpmath
    n = 1_000_000; mpmath.mp.prec = n + 64
    v = int(mpmath.floor(mpmath.e * mpmath.mpf(2)**(n - 2)))          # '10.' followed by the fractional digits
    bits = np.array(list(format(v, 'b')[:n]), dtype=np.uint8)
    r = battery(bits)
    ref = {'Frequency (monobit)': (0, 0.953749), 'Block frequency (M=128)': (0, 0.211072), 'Cumulative sums': (0, 0.669887),
           'Cumulative sums (reverse)': (1, 0.724266), 'Runs': (0, 0.561917), 'Longest run of ones': (0, 0.718945),
           'Binary matrix rank': (0, 0.306156), 'Discrete Fourier transform': (0, 0.847187),
           'Non-overlapping templates (m=9)': (0, 0.078790), 'Overlapping templates (m=9)': (0, 0.110434),
           "Maurer's universal": (0, 0.282568), 'Approximate entropy (m=10)': (0, 0.700073),
           'Random excursions': (4, 0.786868), 'Random excursions variant': (8, 0.826009),
           'Serial (m=16)': (0, 0.766182), 'Linear complexity (M=500)': (0, 0.826335)}
    rows = []
    for name, (idx, expect) in ref.items():
        got = r[name.replace(' (reverse)', '')][idx]
        rows.append((name, expect, got, abs(got - expect) < 5e-6))
    return rows, sum(len(x) for x in r.values())

if __name__ == '__main__':
    rows, total = validate()
    print(f'P-values per sequence: {total}')
    for name, e, g, ok in rows: print(f'{name:36s} reference {e:.6f}   computed {g:.6f}   {"OK" if ok else "MISMATCH"}')
