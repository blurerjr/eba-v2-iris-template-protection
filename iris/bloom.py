"""
Keyed Bloom-filter transform of an iris code (after Rathgeb et al., 2013), used before EBA-v2 encryption.

Iris code: 20 rows (row 0 at the pupil) x 480 bit columns, the real and imaginary phase bits of 240 angular positions
interleaved (see iris.encode).  Masked bits are marked in a mask of the same shape.

1. Words.  Four codes are formed, from rows {0,2,4,6,8}, {1,3,5,7,9}, {10,...,18} and {11,...,19}.  In each code,
   every angular position gives one W = 10-bit word: the real and imaginary bits of its five rows.  A word with any
   masked bit is not used.
2. Blocks.  Each code is cut into blocks of L = 8 angular positions, starting every STRIDE = 4 positions and wrapping
   round the iris, which gives 60 blocks per code and 240 blocks in all.
3. Bloom filters.  Each block becomes a 2^W = 1,024-bit Bloom filter: bit sigma_j(v) is set for every word v in the
   block.  sigma_j is a secret permutation of {0, ..., 1023}, one per block, drawn from a 16-byte transform key by
   ranking 1,024 32-bit values of an EBA-v2 keystream (CBC encryption of zeros under that key, IV = 0).
4. Comparison.  For blocks j with at least one set bit in either template, the dissimilarity is
   |b_j XOR b'_j| / (|b_j| + |b'_j|), averaged over those blocks.  No shifting is needed: word order inside a block is lost.

Because reference and probe are transformed with the same key, scores do not depend on the key; templates made
under different keys share no index structure, and only the number of set bits per block is invariant.
"""
import ctypes, numpy as np
from common import L as LIB, EBA

W, BL, STRIDE = 10, 8, 4
GROUPS = [tuple(range(0, 10, 2)), tuple(range(1, 10, 2)), tuple(range(10, 20, 2)), tuple(range(11, 20, 2))]
NCOL = 240
STARTS = list(range(0, NCOL, STRIDE))                  # 60 blocks per code, wrapping round
K = len(GROUPS) * len(STARTS)                          # 240 blocks
SIZE = 2 ** W                                          # 1,024 bits per block
TEMPLATE_BYTES = K * SIZE // 8                         # 30,720 bytes

def words(T, M):
    """T, M: (n, 20, 480) bool.  Returns words (n, 4, 240) int and invalid flags (n, 4, 240) bool."""
    T, M = np.asarray(T), np.asarray(M)
    if T.ndim == 2: T, M = T[None], M[None]
    ws, bad = [], []
    for rows in GROUPS:
        bits = np.stack([T[:, r, p::2] for r in rows for p in (0, 1)], 1).astype(np.int64)
        msk = np.stack([M[:, r, p::2] for r in rows for p in (0, 1)], 1)
        ws.append((bits << np.arange(W)[None, :, None]).sum(1)); bad.append(msk.any(1))
    return np.stack(ws, 1), np.stack(bad, 1)

def permutations(key):
    """240 secret permutations of {0..1023} from a 16-byte key (EBA-v2 keystream), shape (240, 1024)."""
    n = K * SIZE * 4; zeros = bytes(n); out = ctypes.create_string_buffer(n)
    LIB.cbc_encrypt(EBA, key, bytes(16), zeros, out, n)
    r = np.frombuffer(out.raw, np.uint32).reshape(K, SIZE)
    return np.argsort(r, axis=1, kind='stable').astype(np.int64)

def transform(T, M, key=None):
    """Bloom-filter templates (n, 240, 1024) bool; key=None gives the unkeyed filters (sigma = identity)."""
    wd, bad = words(T, M); n = wd.shape[0]
    bf = np.zeros((n, len(GROUPS), len(STARTS), SIZE), bool)
    for j, s in enumerate(STARTS):
        cols = [(s + c) % NCOL for c in range(BL)]
        w, b = wd[:, :, cols], bad[:, :, cols]
        ii, gg, cc = np.nonzero(~b)
        bf[ii, gg, j, w[ii, gg, cc]] = True
    bf = bf.reshape(n, K, SIZE)
    if key is not None:
        P = permutations(key); out = np.zeros_like(bf)
        rows = np.arange(K)[:, None]
        for i in range(n): out[i][rows, P] = bf[i]
        bf = out
    return bf

def transform_packed(T, M, key=None, chunk=64):
    """As transform, but returns the filters packed into 64-bit words, (n, 240, 16) uint64, built in chunks."""
    out = []
    for a in range(0, len(T), chunk): out.append(_pk(transform(T[a:a + chunk], M[a:a + chunk], key)))
    return np.concatenate(out)

def pack(bf): return np.packbits(bf.reshape(-1)).tobytes()
def unpack(data): return np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool).reshape(K, SIZE)

def _pk(A): return np.packbits(A, axis=-1).view(np.uint64)

def _dis_rows(pa, pb, chunk=16):
    ca, cb = np.bitwise_count(pa).sum(-1), np.bitwise_count(pb).sum(-1)
    out = np.empty((len(pa), len(pb)))
    for a in range(0, len(pa), chunk):
        x = np.bitwise_count(pa[a:a + chunk, None] ^ pb[None]).sum(-1).astype(np.float64)
        den = (ca[a:a + chunk, None] + cb[None]).astype(np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            r = np.where(den > 0, x / den, np.nan); n = (den > 0).sum(-1)
            out[a:a + chunk] = np.where(n > 0, np.nansum(r, axis=-1) / np.maximum(n, 1), np.nan)
    return out

_G = {}
def _work(rng): return _dis_rows(_G['a'][rng[0]:rng[1]], _G['b'])

def dissimilarity_packed(PA, PB, workers=1):
    """PA: (nA, 240, 16), PB: (nB, 240, 16) packed filters -> (nA, nB) mean block dissimilarity (NaN if no block is used)."""
    if workers <= 1 or len(PA) < 64: return _dis_rows(PA, PB)
    import multiprocessing as mp
    _G['a'], _G['b'] = PA, PB; edges = np.linspace(0, len(PA), 4 * workers + 1).astype(int)
    with mp.get_context('fork').Pool(workers) as pool: parts = pool.map(_work, list(zip(edges[:-1], edges[1:])))
    return np.concatenate(parts)

def dissimilarity(A, B):
    """A: (nA, 240, 1024), B: (nB, 240, 1024) bool -> (nA, nB) mean block dissimilarity (NaN if no block is used)."""
    return _dis_rows(_pk(A), _pk(B))

def counts(A):
    """Number of set bits in each block (the only key-invariant feature), (n, 240); A bool or packed."""
    return np.bitwise_count(A if A.dtype == np.uint64 else _pk(A)).sum(-1)

def count_distance(CA, CB, chunk=256):
    """Linkage attack score from set-bit counts: sum |c - c'| / sum (c + c')."""
    CA, CB = CA.astype(np.float64), CB.astype(np.float64); out = np.empty((len(CA), len(CB)))
    for a in range(0, len(CA), chunk):
        d = np.abs(CA[a:a + chunk, None] - CB[None]).sum(-1); s = (CA[a:a + chunk, None] + CB[None]).sum(-1)
        out[a:a + chunk] = d / np.maximum(s, 1)
    return out

def dsys(mated, nonmated, omega=1.0, grid=2000):
    """Global unlinkability measure D<->sys of Gomez-Barrero et al. (2018): 0 = fully unlinkable, 1 = fully linkable.
    Score densities by Gaussian kernel density estimation; dissimilarity scores (low = mated)."""
    from scipy.stats import gaussian_kde
    m, nm = np.asarray(mated, float), np.asarray(nonmated, float); m, nm = m[~np.isnan(m)], nm[~np.isnan(nm)]
    rng = np.random.default_rng(0)
    if nm.size > 200_000: nm = rng.choice(nm, 200_000, replace=False)
    if m.size > 200_000: m = rng.choice(m, 200_000, replace=False)
    lo, hi = min(m.min(), nm.min()), max(m.max(), nm.max()); pad = 0.05 * (hi - lo + 1e-12)
    s = np.linspace(lo - pad, hi + pad, grid); pm, pn = gaussian_kde(m)(s), gaussian_kde(nm)(s)
    lr = pm / np.maximum(pn, 1e-300)
    d = np.where(omega * lr > 1, 2 * (omega * lr / (1 + omega * lr)) - 1, 0.0)
    return float(np.trapezoid(pm * d, s)), (s, pm, pn, d)
