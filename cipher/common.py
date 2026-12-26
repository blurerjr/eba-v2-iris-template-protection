import ctypes, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
L = ctypes.CDLL(os.path.join(HERE, 'libciphers.so'))
EBA, BF, AES = 0, 1, 2
NAMES = {EBA: 'EBA-v2', BF: 'Blowfish', AES: 'AES-128'}
NBITS = {EBA: 128, BF: 64, AES: 128}
c_int, c_long, c_u64 = ctypes.c_int, ctypes.c_long, ctypes.c_uint64
P = np.ctypeslib.ndpointer
L.self_test.restype = c_int
L.round_trip.restype = c_long; L.round_trip.argtypes = [c_int, c_u64, c_long]
L.exp_avalanche_pt.argtypes = [c_int, c_u64, c_long, c_int, c_int, P(np.uint16)]
L.exp_avalanche_key.argtypes = [c_int, c_u64, c_long, P(np.uint16)]
L.exp_key_sensitivity.argtypes = [c_int, c_u64, c_long, P(np.uint16)]
L.exp_sac_pt.argtypes = [c_int, c_u64, c_long, c_int, c_int, P(np.uint32), ctypes.c_void_p]
L.exp_sac_key.argtypes = [c_int, c_u64, c_long, P(np.uint32)]
L.exp_bic.argtypes = [c_int, c_u64, c_long, c_int, P(np.uint32), P(np.uint32)]
L.gen_stream.argtypes = [c_int, c_int, c_int, c_u64, c_long, P(np.uint8)]
L.time_op.argtypes = [c_int, c_int, c_long, c_int, c_int, c_u64, P(np.float64)]
L.get_sboxes.argtypes = [c_int, ctypes.c_char_p, P(np.uint32)]
L.cbc_encrypt.argtypes = [c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, c_long]
L.cbc_decrypt.argtypes = [c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, c_long]
L.encrypt_one.argtypes = [c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
RES = os.path.join(os.path.dirname(HERE), 'results'); FIG = os.path.join(os.path.dirname(HERE), 'figs')
def stream_bits(cid, typ, rounds, seed, nbits=1_000_000):
    buf = np.zeros(nbits // 8, dtype=np.uint8); L.gen_stream(cid, typ, rounds, seed, buf.size, buf)
    return np.unpackbits(buf)
