import ctypes, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
L = ctypes.CDLL(os.path.join(HERE, 'libciphers.so'))
EBA, BF, AES = 0, 1, 2
NAMES = {EBA: 'EBA-v2', BF: 'Blowfish', AES: 'AES-128'}
c_int, c_long, c_u64, cp = ctypes.c_int, ctypes.c_long, ctypes.c_uint64, ctypes.c_char_p
L.self_test.restype = c_int
L.round_trip.restype = c_long; L.round_trip.argtypes = [c_int, c_u64, c_long]
L.ctx_bytes.restype = c_int; L.ctx_bytes.argtypes = [c_int]
L.encrypt_one.argtypes = [c_int, cp, cp, cp]
L.cbc_encrypt.argtypes = [c_int, cp, cp, cp, cp, c_long]
L.cbc_decrypt.argtypes = [c_int, cp, cp, cp, cp, c_long]
L.time_op.argtypes = [c_int, c_int, c_long, c_int, c_int, c_u64, np.ctypeslib.ndpointer(np.float64)]
OUT = os.environ.get('EBA_OUT', os.path.join(os.path.dirname(HERE), 'results'))
os.makedirs(OUT, exist_ok=True)
P8 = np.ctypeslib.ndpointer(np.uint8)
L.gen_stream.argtypes = [c_int, c_int, c_int, c_u64, c_long, P8]
def stream_bits(cid, typ, rounds, seed, nbits=1_000_000):
    """NIST data type typ (0 CTR keystream, 1 plaintext avalanche, 2 key avalanche, 3 low-density plaintext, 4 CBC chaining)."""
    buf = np.zeros(nbits // 8, dtype=np.uint8); L.gen_stream(cid, typ, rounds, seed, buf.size, buf)
    return np.unpackbits(buf)
