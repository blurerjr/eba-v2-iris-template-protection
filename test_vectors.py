"""Build the C library and check the EBA-v2 test vectors of the paper (Table 1) and the built-in known-answer tests.
usage: python test_vectors.py"""
import ctypes, os, subprocess, sys
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cipher')
lib = os.path.join(here, 'libciphers.so')
if not os.path.exists(lib):
    subprocess.run(['gcc', '-O2', '-fPIC', '-shared', '-o', lib, os.path.join(here, 'ciphers.c')], check=True)
L = ctypes.CDLL(lib)
assert L.self_test() == 0, 'known-answer tests failed'
key = bytes(range(16))
vectors = [('00000000000000000000000000000000', '8C940BE4F138BE269CB715DF59877D27'),
           ('0123456789ABCDEFFEDCBA9876543210', '3A9955C2E9AAC27838DEC8E91F317A9D')]
for pt, ct in vectors:
    out = ctypes.create_string_buffer(16)
    L.encrypt_one(0, key, bytes.fromhex(pt), out)
    got = out.raw.hex().upper()
    print(pt, '->', got, 'OK' if got == ct else 'MISMATCH (expected %s)' % ct)
    if got != ct: sys.exit(1)
print('All known-answer tests passed (Blowfish, AES-128 FIPS 197, EBA-v2).')
