"""Write pi_words.h: the hexadecimal digits of the fractional part of pi as 2,092 32-bit words (needs mpmath)."""
import os, sys, mpmath
N = 2092
mpmath.mp.dps = int(N * 8 * 1.2042) + 50
h = int(mpmath.floor((mpmath.pi - 3) * mpmath.mpf(16) ** (N * 8)))
W = [(h >> (32 * (N - 1 - i))) & 0xFFFFFFFF for i in range(N)]
assert W[0] == 0x243F6A88 and W[18] == 0xD1310BA6 and W[18 + 256] == 0x4B7A70E9   # Blowfish P1, S1[0], S2[0]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pi_words.h')
with open(out, 'w') as f:
    f.write('/* Hexadecimal digits of the fractional part of pi, as 32-bit words (generated with mpmath). */\n')
    f.write('static const uint32_t PI_WORDS[%d] = {\n' % N)
    for i in range(0, N, 8):
        f.write('  ' + ', '.join('0x%08XU' % w for w in W[i:i + 8]) + ',\n')
    f.write('};\n')
print('wrote', out)
