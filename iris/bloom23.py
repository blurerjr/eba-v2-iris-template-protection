"""Structure-preserving feature re-arrangement of Gomez-Barrero et al. (Inf. Sci. 2016), applied before the Bloom filters of bloom.py.

In [23] the iris code is cut into blocks; groups of B blocks are stacked vertically and the rows of each stacked group are
permuted under a key before the Bloom filters are built, so that the words of a block draw their bits from several blocks.
Here the same is done on the four codes of bloom.py (10 bit-rows each: the real and imaginary bits of five iris rows):
each code is cut into segments of `seg` angular positions, B consecutive segments form a group, the 10*B bit-rows of a group
are permuted under the key, and the code is cut back into segments.  Masks travel with their bits.  The Bloom filters are
then built as in bloom.py (with or without its secret index permutation).
"""
import numpy as np, ctypes
import bloom
from common import L as LIB, EBA

def _keystream(key, n):
    zeros = bytes(n); out = ctypes.create_string_buffer(n); LIB.cbc_encrypt(EBA, key, bytes(16), zeros, out, n); return out.raw

def bitrows(T, M):
    """(n, 4, 10, 240) bits and masks of the four codes of bloom.py."""
    bits, msk = [], []
    for rows in bloom.GROUPS:
        bits.append(np.stack([T[:, r, p::2] for r in rows for p in (0, 1)], 1)); msk.append(np.stack([M[:, r, p::2] for r in rows for p in (0, 1)], 1))
    return np.stack(bits, 1).astype(bool), np.stack(msk, 1).astype(bool)

def row_permutations(key, B, seg, ncol=240):
    """One permutation of the 10*B stacked rows per (code, group), from an EBA-v2 keystream under `key`."""
    ng = (ncol // seg) // B; R = 10 * B; n = 4 * ng * R * 4
    r = np.frombuffer(_keystream(key, n + (-n) % 16), np.uint32)[: 4 * ng * R].reshape(4, ng, R)
    return np.argsort(r, axis=2, kind='stable')

def rearrange(bits, msk, key, B, seg):
    """bits, msk: (n, 4, 10, 240).  Returns the re-arranged arrays of the same shape."""
    n, P, W, C = bits.shape; ng = (C // seg) // B; perm = row_permutations(key, B, seg, C)
    # (n, P, 10, ng, B, seg) -> stack the B segments of a group vertically: (n, P, ng, B*10, seg)
    def go(a):
        x = a.reshape(n, P, W, ng, B, seg).transpose(0, 1, 3, 4, 2, 5).reshape(n, P, ng, B * W, seg)
        x = np.take_along_axis(x, perm[None, :, :, :, None].repeat(n, 0).repeat(seg, 4), axis=3)
        return x.reshape(n, P, ng, B, W, seg).transpose(0, 1, 4, 2, 3, 5).reshape(n, P, W, C)
    return go(bits), go(msk)

def words_from_bits(bits, msk):
    w = (bits.astype(np.int64) << np.arange(10)[None, None, :, None]).sum(2); return w, msk.any(2)

def filters(bits, msk, block=8, stride=8, skip=True):
    """Unkeyed Bloom filters (n, K, 1024) from (re-arranged) bit-rows; blocks wrap round the iris."""
    wd, bad = words_from_bits(bits, msk); n, P, C = wd.shape
    if not skip: bad = np.zeros_like(bad)
    starts = list(range(0, C, stride)); bf = np.zeros((n, P, len(starts), 1024), bool)
    for j, s in enumerate(starts):
        cols = [(s + c) % C for c in range(block)]; w, b = wd[:, :, cols], bad[:, :, cols]
        ii, pp, cc = np.nonzero(~b); bf[ii, pp, j, w[ii, pp, cc]] = True
    return bf.reshape(n, P * len(starts), 1024)

def transform23(T, M, key, B, seg=8, block=8, stride=8, skip=True):
    bits, msk = bitrows(T, M); bits, msk = rearrange(bits, msk, key, B, seg)
    return filters(bits, msk, block, stride, skip)
