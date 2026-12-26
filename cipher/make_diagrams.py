"""Schematic figures for the paper: system overview and EBA-v2 structure."""
import os, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG
INK, MUTED, EDGE, BLUE, TINT, WARM = '#0b0b0b', '#52514e', '#6b6a66', '#2a78d6', '#e8f1fb', '#fdeee7'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
def box(ax, x, y, w, h, text, fc='white', ec=EDGE, lw=1.0, fs=8.5, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle='round,pad=0.0,rounding_size=0.08', fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=color, fontweight='bold' if bold else 'normal', linespacing=1.25)
def arrow(ax, x0, y0, x1, y1, color=EDGE, lw=1.0, style='-|>'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9))
def line(ax, xs, ys, color=EDGE, lw=1.0): ax.plot(xs, ys, color=color, lw=lw, solid_capstyle='round')
def op(ax, x, y, sym, r=0.16):
    ax.add_patch(Circle((x, y), r, fc='white', ec=INK, lw=1.0, zorder=3)); ax.text(x, y, sym, ha='center', va='center', fontsize=9, zorder=4)
def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.png')); fig.savefig(os.path.join(FIG, name + '.pdf')); plt.close(fig)

# ---------------------------------------------------------------- Fig: system overview (keyed Bloom filters + EBA-v2 + HMAC)
ORANGE = '#eb6834'
fig, ax = plt.subplots(figsize=(7.2, 5.3)); ax.set_xlim(0, 18); ax.set_ylim(0, 12.6); ax.axis('off')
H, FS = 1.05, 7
def row(y, items):                     # items: (centre x, width, text, kwargs)
    for i, (x, w, t, kw) in enumerate(items):
        box(ax, x, y, w, H, t, fs=FS, lw=0.9, **kw)
        if i: px, pw = items[i-1][0], items[i-1][1]; arrow(ax, px + pw/2, y, x - w/2, y, lw=0.9)
hi = dict(fc=TINT, ec=BLUE)
ax.text(0.05, 12.2, '(a) Enrolment', fontsize=9, fontweight='bold', color=INK)
row(11.0, [(1.15, 2.1, 'Iris image', {}), (4.15, 3.3, 'Segmentation\n(Hough transforms)', {}), (7.65, 3.1, 'Normalisation\n(20 × 240)', {}), (11.0, 3.0, 'Log-Gabor\nphase coding', {}), (15.6, 4.2, 'Iris code ‖ mask\n20 × 480 bits each', {})])
row(9.0, [(1.15, 2.1, 'Passphrase', {}), (5.25, 5.2, 'PBKDF2-HMAC-SHA256\n600,000 iterations, 16-byte salt', {}), (10.5, 4.0, 'K$_E$ (128 bits), K$_M$ (256),\nK$_T$ (128 bits)', {}), (15.6, 4.2, 'Keyed Bloom filters\n240 × 1,024 bits', hi)])
arrow(ax, 15.6, 11.0 - H/2, 15.6, 9.0 + H/2, lw=0.9)
box(ax, 15.6, 7.0, 4.2, H, 'EBA-v2 in CBC mode,\nrandom 16-byte IV', fs=FS, lw=1.2, **hi); arrow(ax, 15.6, 9.0 - H/2, 15.6, 7.0 + H/2, lw=0.9)
box(ax, 10.5, 7.0, 4.0, H, 'HMAC-SHA256 tag over\nsalt ‖ IV ‖ ciphertext', fs=FS, lw=0.9); arrow(ax, 15.6 - 2.1, 7.0, 10.5 + 2.0, 7.0, lw=0.9)
box(ax, 4.3, 7.0, 5.6, H, 'Stored record (30,784 bytes):\nsalt ‖ IV ‖ ciphertext ‖ tag', fc=WARM, ec=ORANGE, lw=1.2, fs=FS); arrow(ax, 10.5 - 2.0, 7.0, 4.3 + 2.8, 7.0, lw=0.9)
line(ax, [0.05, 17.95], [5.95, 5.95], color='#d0cfca', lw=0.8)
ax.text(0.05, 5.45, '(b) Verification', fontsize=9, fontweight='bold', color=INK)
row(4.3, [(1.15, 2.1, 'Probe image', {}), (5.0, 4.8, 'Segmentation, normalisation\nand coding', {}), (10.5, 4.0, 'Keyed Bloom filters\nof the probe', hi)])
row(2.2, [(1.15, 2.1, 'Passphrase,\nstored record', {}), (5.0, 4.8, 'Derive K$_E$, K$_M$, K$_T$;\ncheck the tag', {}), (10.5, 4.0, 'EBA-v2 CBC decryption\nof the reference filters', hi)])
ax.text(7.95, 2.1, 'valid', fontsize=FS, color=MUTED, ha='center', va='top')
box(ax, 5.0, 0.45, 4.8, 0.7, 'Reject (tag invalid)', fs=FS, color=MUTED, ec='#b8b7b2', lw=0.9); arrow(ax, 5.0, 2.2 - H/2, 5.0, 0.8, lw=0.9)
ax.plot([6.9, 6.9, 9.0], [2.2 + H/2, 3.25, 3.25], color=EDGE, lw=0.9, ls=(0, (2, 2)))
ax.annotate('', xy=(9.0, 4.3 - H/2), xytext=(9.0, 3.25), arrowprops=dict(arrowstyle='-|>', color=EDGE, lw=0.9, ls=(0, (2, 2)), shrinkA=0, shrinkB=0, mutation_scale=8))
ax.text(7.95, 3.35, 'K$_T$', fontsize=FS, color=MUTED, ha='center', va='bottom')
box(ax, 14.2, 3.25, 2.6, H, 'Block\ndissimilarity DS', fs=FS, lw=0.9); box(ax, 16.95, 3.25, 1.9, H, 'Accept if\nDS ≤ t', fs=FS, lw=0.9); arrow(ax, 15.5, 3.25, 16.0, 3.25, lw=0.9)
line(ax, [12.5, 12.6, 12.6], [4.3, 4.3, 3.45], lw=0.9); arrow(ax, 12.6, 3.45, 12.9, 3.45, lw=0.9)
line(ax, [12.5, 12.6, 12.6], [2.2, 2.2, 3.05], lw=0.9); arrow(ax, 12.6, 3.05, 12.9, 3.05, lw=0.9)
save(fig, 'fig_system_overview')

# ---------------------------------------------------------------- Fig: EBA-v2 structure
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 5.6), gridspec_kw={'width_ratios': [1.0, 1.25]})
for a in (a1, a2): a.axis('off')
a1.set_xlim(0, 6.4); a1.set_ylim(0, 11.6); a2.set_xlim(0, 9.0); a2.set_ylim(0, 11.6)
a1.text(0.0, 11.3, '(a) Encryption', fontsize=9.5, fontweight='bold')
xl, xr = 1.6, 4.8
box(a1, 3.2, 10.55, 3.4, 0.55, 'Plaintext (128 bits)'); op(a1, 3.2, 9.75, '⊕'); arrow(a1, 3.2, 10.27, 3.2, 9.92); a1.text(3.55, 9.75, 'Wᵢₙ', fontsize=9.5, va='center')
line(a1, [3.2, 3.2], [9.58, 9.3]); line(a1, [xl, xr], [9.3, 9.3]); arrow(a1, xl, 9.3, xl, 8.9); arrow(a1, xr, 9.3, xr, 8.9)
a1.text(xl - 0.25, 9.05, 'L', fontsize=8.5, ha='right', style='italic'); a1.text(xr + 0.25, 9.05, 'R', fontsize=8.5, style='italic')
a1.add_patch(FancyBboxPatch((0.25, 5.2), 5.9, 3.65, boxstyle='round,pad=0.0,rounding_size=0.12', fc='#fafaf8', ec='#c9c8c3', lw=0.9, ls=(0, (4, 3))))
a1.text(3.2, 8.55, 'round i = 1 … 16', fontsize=8, color=MUTED, ha='center')
op(a1, xl, 8.1, '⊕'); line(a1, [xl, xl], [8.9, 8.27]); a1.text(xl - 0.3, 8.1, 'Pᵢ', fontsize=9.5, ha='right', va='center')
box(a1, 3.2, 7.2, 1.2, 0.6, 'F', fc=TINT, ec=BLUE, lw=1.3, bold=True)
line(a1, [xl, xl], [7.93, 6.1]); arrow(a1, xl, 7.2, 3.2 - 0.6, 7.2); op(a1, xr, 7.2, '⊕'); arrow(a1, 3.2 + 0.6, 7.2, xr - 0.17, 7.2); line(a1, [xr, xr], [8.9, 7.37]); line(a1, [xr, xr], [7.03, 6.1])
line(a1, [xl, xr], [6.1, 5.45]); line(a1, [xr, xl], [6.1, 5.45]); a1.text(3.2, 6.15, 'swap', fontsize=7.5, color=MUTED, ha='center')
arrow(a1, xl, 5.45, xl, 4.75); arrow(a1, xr, 5.45, xr, 4.75)
a1.text(3.2, 4.45, 'undo the last swap', fontsize=8, color=MUTED, ha='center')
op(a1, xl, 3.7, '⊕'); op(a1, xr, 3.7, '⊕'); line(a1, [xl, xl], [4.75, 3.87]); line(a1, [xr, xr], [4.75, 3.87]); a1.text(xl - 0.3, 3.7, 'P₁₈', fontsize=8.5, ha='right', va='center'); a1.text(xr + 0.3, 3.7, 'P₁₇', fontsize=8.5, va='center')
line(a1, [xl, xl], [3.53, 3.0]); line(a1, [xr, xr], [3.53, 3.0]); line(a1, [xl, xr], [3.0, 3.0]); arrow(a1, 3.2, 3.0, 3.2, 2.52)
op(a1, 3.2, 2.35, '⊕'); a1.text(3.55, 2.35, 'Wₒᵤₜ', fontsize=9.5, va='center'); arrow(a1, 3.2, 2.18, 3.2, 1.68); box(a1, 3.2, 1.4, 3.4, 0.55, 'Ciphertext (128 bits)')
a2.text(0.0, 11.3, '(b) Round function F', fontsize=9.5, fontweight='bold')
box(a2, 4.5, 10.55, 7.6, 0.55, '64-bit input, split into bytes b₀ … b₇'); bx = [0.95 + i * 1.015 for i in range(8)]
for i, x in enumerate(bx):
    arrow(a2, x, 10.27, x, 9.5); box(a2, x, 9.15, 0.82, 0.62, f'S{"₁₂₃₄₅₆₇₈"[i]}', fc=TINT, ec=BLUE, lw=1.1); a2.text(x + 0.12, 8.6, '32', fontsize=6.5, color=MUTED, ha='left')
def half(x0, x1, x2, x3, label, yb):
    xm = (x0 + x1) / 2; op(a2, xm, 7.75, '⊞'); line(a2, [x0, x0, xm - 0.12], [8.84, 7.95, 7.83]); line(a2, [x1, x1, xm + 0.12], [8.84, 7.95, 7.83])
    xm2 = (xm + x2) / 2; op(a2, xm2, 6.7, '⊕'); line(a2, [xm, xm, xm2 - 0.12], [7.58, 6.95, 6.8]); line(a2, [x2, x2, xm2 + 0.12], [8.84, 6.95, 6.8])
    xm3 = (xm2 + x3) / 2; op(a2, xm3, 5.65, '⊞'); line(a2, [xm2, xm2, xm3 - 0.12], [6.53, 5.9, 5.75]); line(a2, [x3, x3, xm3 + 0.12], [8.84, 5.9, 5.75])
    line(a2, [xm3, xm3], [5.48, 4.75]); a2.text(xm3 + 0.22, 5.05, label, fontsize=9, style='italic'); return xm3
xa = half(*bx[:4], 'A', 0); xb = half(*bx[4:], 'B', 0)
a2.add_patch(FancyBboxPatch((1.0, 2.85), 7.0, 1.95, boxstyle='round,pad=0.0,rounding_size=0.1', fc='#fafaf8', ec='#c9c8c3', lw=0.9, ls=(0, (4, 3)))); a2.text(4.5, 3.07, 'pseudo-Hadamard\ntransform', fontsize=7, color=MUTED, ha='center', va='center')
box(a2, 2.75, 3.75, 2.6, 0.6, 'A + B  mod 2³²'); box(a2, 6.25, 3.75, 2.6, 0.6, 'A + 2B  mod 2³²')
for src, dx in ((xa, -0.45), (xb, 0.45)):
    for dst in (2.75, 6.25): arrow(a2, src, 4.75, dst + dx, 4.07)
arrow(a2, 2.75, 3.45, 2.75, 2.2); arrow(a2, 6.25, 3.45, 6.25, 2.2); box(a2, 4.5, 1.9, 7.6, 0.55, '64-bit output:  (A + B) ‖ (A + 2B)')
a2.text(0.3, 0.9, '⊞  addition modulo 2³²        ⊕  bitwise exclusive OR\nS₁ … S₈  key-dependent 8 → 32-bit S-boxes', fontsize=8, color=MUTED, linespacing=1.5)
fig.tight_layout(w_pad=0.5); save(fig, 'fig_eba_structure')
print('ok')
