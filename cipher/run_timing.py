"""Software performance in one C harness (gcc -O2, single thread, no hardware AES).  CBC mode; times in nanoseconds."""
import sys, os, json, time, hashlib, hmac, platform, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
assert L.self_test() == 0
TEMPLATE_BYTES = 2400          # 9,600-bit iris code + 9,600-bit noise mask
def run(cid, what, nbytes, reps, inner):
    ns = np.zeros(reps); L.time_op(cid, what, nbytes, reps, inner, 9000 + 10*cid + what, ns)
    q1, med, q3 = np.percentile(ns, [25, 50, 75]); return dict(median_ns=float(med), q1_ns=float(q1), q3_ns=float(q3), reps=reps, inner=inner)
out = {'environment': dict(cpu=subprocess.run("lscpu | grep 'Model name' | sed 's/.*: *//'", shell=True, capture_output=True, text=True).stdout.strip(),
                           compiler=subprocess.run('gcc --version | head -1', shell=True, capture_output=True, text=True).stdout.strip(), flags='-O2', python=platform.python_version())}
for cid in (EBA, BF, AES):
    r = {}
    r['key_setup'] = run(cid, 0, 16, 1000, 20 if cid != AES else 2000)
    r['template_encrypt'] = run(cid, 1, TEMPLATE_BYTES, 1000, 50)
    r['template_decrypt'] = run(cid, 2, TEMPLATE_BYTES, 1000, 50)
    r['template_setup_plus_encrypt'] = run(cid, 3, TEMPLATE_BYTES, 1000, 10)
    r['template_setup_plus_decrypt'] = run(cid, 4, TEMPLATE_BYTES, 1000, 10)
    r['bulk_encrypt_1MiB'] = run(cid, 1, 1 << 20, 200, 1)
    r['bulk_decrypt_1MiB'] = run(cid, 2, 1 << 20, 200, 1)
    r['throughput_enc_MBps'] = (1 << 20) / r['bulk_encrypt_1MiB']['median_ns'] * 1e9 / 1e6
    r['throughput_dec_MBps'] = (1 << 20) / r['bulk_decrypt_1MiB']['median_ns'] * 1e9 / 1e6
    r['ns_per_byte_enc'] = r['bulk_encrypt_1MiB']['median_ns'] / (1 << 20)
    r['ns_per_block_enc'] = r['ns_per_byte_enc'] * (NBITS[cid] // 8)
    r['context_bytes'] = int(L.ctx_bytes(cid))
    out[NAMES[cid]] = r
    print(NAMES[cid], {k: (round(v['median_ns']) if isinstance(v, dict) else round(v, 2)) for k, v in r.items()}, flush=True)
# protection-scheme overheads (Python standard library = OpenSSL): PBKDF2-HMAC-SHA256 with 600,000 iterations, HMAC-SHA256 tag
def med(f, n):
    t = []
    for _ in range(n): a = time.perf_counter_ns(); f(); t.append(time.perf_counter_ns() - a)
    return float(np.median(t))
salt = os.urandom(16); msg = os.urandom(TEMPLATE_BYTES + 16); hk = os.urandom(32)
out['scheme'] = dict(pbkdf2_600k_ms=med(lambda: hashlib.pbkdf2_hmac('sha256', b'correct horse battery staple', salt, 600_000, 48), 15) / 1e6,
                     hmac_sha256_template_us=med(lambda: hmac.new(hk, msg, hashlib.sha256).digest(), 2000) / 1e3)
print('scheme', out['scheme'])
json.dump(out, open(os.path.join(RES, 'timing.json'), 'w'), indent=1)
