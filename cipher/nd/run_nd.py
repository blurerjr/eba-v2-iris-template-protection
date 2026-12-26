"""Neural distinguishers (after Gohr, CRYPTO 2019) on reduced-round EBA-v2 and Blowfish.
For each cipher and number of rounds r: samples are ciphertext pairs (C, C') under a fresh random key per sample, with
P' = P xor delta (label 1) or P' random (label 0); delta flips the least significant bit of the right half, so the first
round passes the difference unchanged.  A multilayer perceptron sees the bits of C, C' and C xor C' and is tested on
fresh samples.  usage: run_nd.py <out.json> [n_train] [n_test]"""
import sys, json, time, ctypes, numpy as np
from sklearn.neural_network import MLPClassifier
from scipy.stats import binomtest
L = ctypes.CDLL(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'libnd.so')); assert L.self_test() == 0
P8 = np.ctypeslib.ndpointer(np.uint8)
L.nd_pairs.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_long, P8, P8, P8]
EBA, BF = 0, 1; NB = {EBA: 16, BF: 8}; NAME = {EBA: 'EBA-v2', BF: 'Blowfish'}
def data(cid, rounds, seed, n):
    nb = NB[cid]; d = np.zeros(nb, np.uint8); d[nb - 1] = 1
    X = np.zeros(n * 2 * nb, np.uint8); y = np.zeros(n, np.uint8); L.nd_pairs(cid, rounds, seed, n, d, X, y)
    X = X.reshape(n, 2, nb); F = np.concatenate([X[:, 0], X[:, 1], X[:, 0] ^ X[:, 1]], 1)
    return np.unpackbits(F, axis=1).astype(np.float32), y
out = sys.argv[1]; NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000; NTE = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
res = []
for cid in (EBA, BF):
    for r in range(1, 9):
        t0 = time.time(); Xtr, ytr = data(cid, r, 10_000 * cid + 100 * r + 1, NTR); Xte, yte = data(cid, r, 10_000 * cid + 100 * r + 2, NTE)
        clf = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=1024, learning_rate_init=1e-3, max_iter=30,
                            early_stopping=True, validation_fraction=0.1, n_iter_no_change=4, random_state=0)
        clf.fit(Xtr, ytr); acc = float((clf.predict(Xte) == yte).mean()); k = int(round(acc * NTE))
        p = float(binomtest(k, NTE, 0.5, alternative='greater').pvalue)
        res.append(dict(cipher=NAME[cid], rounds=r, train=NTR, test=NTE, accuracy=acc, p_value=p, epochs=int(clf.n_iter_), seconds=time.time() - t0))
        print(NAME[cid], r, 'rounds: accuracy %.4f, p = %.2g, %d epochs, %.0fs' % (acc, p, clf.n_iter_, time.time() - t0), flush=True)
        json.dump(res, open(out, 'w'), indent=1)
        if r >= 3 and acc < 0.505 and len([x for x in res if x['cipher'] == NAME[cid] and x['accuracy'] < 0.505]) >= 2: break
