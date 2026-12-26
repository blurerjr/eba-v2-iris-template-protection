"""Figs. 8 and 9 of the revised manuscript: Bloom-filter score distributions with ROC curves, and unlinkability.
usage: make_figs_bloom.py <folder with bloom_<tag>.json and bloom_scores_<tag>.npz> [output folder]"""
import sys, os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
BLUE, ORANGE, INK = '#2a78d6', '#eb6834', '#0b0b0b'
SRC = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figs')
TAGS = [t for t in (('IrisV1', 'CASIA-IrisV1'), ('IrisInterval', 'CASIA-Iris-Interval')) if os.path.exists(os.path.join(SRC, f'bloom_scores_{t[0]}.npz'))]
def letter(ax, l): ax.text(-0.16, 1.04, l, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')

fig, axs = plt.subplots(len(TAGS), 2, figsize=(6.0, 2.45 * len(TAGS)), squeeze=False)
for r, (tag, label) in enumerate(TAGS):
    z = np.load(os.path.join(SRC, f'bloom_scores_{tag}.npz')); rec = json.load(open(os.path.join(SRC, f'bloom_{tag}.json')))['recognition']
    g, i = z['genuine'], z['impostor_sample']; g, i = g[~np.isnan(g)], i[~np.isnan(i)]
    ax = axs[r, 0]; bins = np.linspace(min(g.min(), i.min()), 1.0, 70)
    ax.hist(i, bins=bins, density=True, color=ORANGE, alpha=0.85, label=f"Impostor (n = {rec['impostor']:,})")
    ax.hist(g, bins=bins, density=True, color=BLUE, alpha=0.85, label=f"Genuine (n = {rec['genuine']:,})")
    ax.axvline(rec['eer_threshold'], color=INK, lw=0.9, ls=(0, (3, 3)))
    ax.set_xlabel('Block dissimilarity DS'); ax.set_ylabel('Density'); ax.set_title(f"{label}: scores (d′ = {rec['dprime']:.2f})"); ax.legend(loc='upper left')
    ax = axs[r, 1]; far, frr = z['far'], z['frr']; ok = far > 0
    ax.plot(far[ok], 1 - frr[ok], color=BLUE, lw=1.8); ax.set_xscale('log'); ax.set_xlim(1e-6 if rec['impostor'] > 1e6 else 1e-5, 1)
    ax.set_ylim(max(0.5, min(0.85, 1 - 1.5 * rec['frr_at_far_1e4'])), 1.005)
    ax.plot([rec['eer']], [1 - rec['eer']], 'o', color=INK, ms=4.5)
    ax.annotate(f"EER = {100 * rec['eer']:.2f}%", (rec['eer'], 1 - rec['eer']), xytext=(8, -14), textcoords='offset points', fontsize=8, color=INK)
    ax.set_xlabel('False accept rate'); ax.set_ylabel('Genuine accept rate'); ax.set_title('ROC curve')
for k, ax in enumerate(axs.flat): letter(ax, 'abcd'[k])
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_bloom_scores_roc.png')); plt.close(fig)

fig, axs = plt.subplots(len(TAGS), 2, figsize=(6.0, 2.3 * len(TAGS)), squeeze=False)
for r, (tag, label) in enumerate(TAGS):
    z = np.load(os.path.join(SRC, f'bloom_scores_{tag}.npz')); ul = json.load(open(os.path.join(SRC, f'bloom_{tag}.json')))['unlinkability']
    for c, (key, xl) in enumerate((('different_keys_filter_comparison', 'DS, filters under different keys'), ('different_keys_set_bit_count_attack', 'Set-bit-count attack score'))):
        ax = axs[r, c]; s, pm, pn = z[f'{key}_grid'], z[f'{key}_pm'], z[f'{key}_pn']
        ax.fill_between(s, pn, color=ORANGE, alpha=0.25, lw=0); ax.plot(s, pn, color=ORANGE, lw=1.4, label='Non-mated')
        ax.fill_between(s, pm, color=BLUE, alpha=0.25, lw=0); ax.plot(s, pm, color=BLUE, lw=1.4, label='Mated')
        m = (pm > 1e-3 * pm.max()) | (pn > 1e-3 * pn.max()); ax.set_xlim(s[m].min(), s[m].max()); ax.set_ylim(0, None)
        ax.set_xlabel(xl); ax.set_ylabel('Density' if c == 0 else ''); ax.set_title(f"{label}: D↔sys = {ul[key]['dsys']:.2f}")
        if r == 0 and c == 0: ax.legend(loc='upper left')
for k, ax in enumerate(axs.flat): letter(ax, 'abcd'[k])
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_unlinkability.png')); plt.close(fig)
print('wrote fig_bloom_scores_roc.png and fig_unlinkability.png to', OUT)
