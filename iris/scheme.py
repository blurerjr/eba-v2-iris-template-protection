"""
Template protection: passphrase -> PBKDF2-HMAC-SHA256 (600,000 iterations, 16-byte salt) -> 16-byte cipher key + 32-byte MAC key;
(template || mask) = 2,400 bytes -> CBC encryption with a random 16-byte IV -> HMAC-SHA256 over salt || IV || ciphertext.
Stored record = salt (16) || IV (16) || ciphertext (2,400) || tag (32) = 2,464 bytes.  Nothing secret is stored.
"""
import os, hmac, hashlib, ctypes, numpy as np
from common import L, EBA
PBKDF2_ITERATIONS = 600_000
class AuthenticationError(Exception): pass

def _keys(passphrase: bytes, salt: bytes, iterations=PBKDF2_ITERATIONS):
    k = hashlib.pbkdf2_hmac('sha256', passphrase, salt, iterations, 48); return k[:16], k[16:]
def pack(template, mask): return np.packbits(np.concatenate([template.ravel(), mask.ravel()])).tobytes()
def unpack(data, shape=(20, 480)):
    b = np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool); n = shape[0] * shape[1]
    return b[:n].reshape(shape), b[n:2 * n].reshape(shape)
def protect(template, mask, passphrase: bytes, cipher=EBA, iterations=PBKDF2_ITERATIONS, salt=None, iv=None):
    salt = salt or os.urandom(16); iv = iv or os.urandom(16); ek, mk = _keys(passphrase, salt, iterations)
    pt = pack(template, mask); ct = ctypes.create_string_buffer(len(pt)); L.cbc_encrypt(cipher, ek, iv, pt, ct, len(pt))
    body = salt + iv + ct.raw; return body + hmac.new(mk, body, hashlib.sha256).digest()
def recover(record: bytes, passphrase: bytes, cipher=EBA, iterations=PBKDF2_ITERATIONS, check_tag=True):
    salt, iv, ct, tag = record[:16], record[16:32], record[32:-32], record[-32:]; ek, mk = _keys(passphrase, salt, iterations)
    if check_tag and not hmac.compare_digest(tag, hmac.new(mk, record[:-32], hashlib.sha256).digest()): raise AuthenticationError('wrong passphrase or modified record')
    pt = ctypes.create_string_buffer(len(ct)); L.cbc_decrypt(cipher, ek, iv, ct, pt, len(ct)); return unpack(pt.raw)
