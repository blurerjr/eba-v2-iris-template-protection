"""Paper figures from the saved results (300 dpi PNG + vector PDF)."""
import sys, os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, FIG, NAMES, NBITS, EBA, BF, AES
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
COL = {EBA: '#2a78d6', BF: '#eb6834', AES: '#1baf7a'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.png')); fig.savefig(os.path.join(FIG, name + '.pdf')); plt.close(fig)
st = json.load(open(os.path.join(RES, 'stats.json')))

# Fig 1: avalanche distributions of EBA-v2 against the ideal binomial law
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for a, (fn, ttl, key) in zip(ax, [('aval_pt_0.npy', 'One plaintext bit flipped', 'avalanche_plaintext/EBA-v2'), ('aval_key_0.npy', 'One key bit flipped', 'avalanche_key/EBA-v2')]):
    d = np.load(os.path.join(RES, fn)); k = np.arange(36, 93); h = np.bincount(d, minlength=129)[k] / d.size
    a.bar(k, h, width=0.72, color=COL[EBA], linewidth=0, label='EBA-v2 (measured)')
    a.plot(k, stats.binom.pmf(k, 128, 0.5), color=INK, lw=1.2, label='Binomial(128, ½)')
    s = st[key]; a.set_title(ttl); a.set_xlabel('Ciphertext bits changed (of 128)')
    a.text(0.02, 0.96, f"n = {s['n']:,}\nmean {s['mean_bits']:.2f}\n({s['mean_pct']:.2f}%)\nSD {s['sd_bits']:.2f}\n(ideal 5.66)", transform=a.transAxes, va='top', fontsize=7.5, color=MUTED)
    a.grid(axis='x', visible=False); a.set_xlim(24, 96)
ax[0].set_ylabel('Relative frequency'); h_, l_ = ax[1].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=8, ncol=2, loc='upper right', bbox_to_anchor=(0.98, 1.06))
save(fig, 'fig_avalanche_distribution')

# Fig 2: SAC matrices of EBA-v2 (deviation of flip probability from 0.5)
cm = LinearSegmentedColormap.from_list('div', ['#eb6834', '#f3f2ee', '#2a78d6'])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for a, (fn, n, ttl, yl, key) in zip(ax, [('sac_pt_0.npy', st['sac_plaintext/EBA-v2']['n'], 'Plaintext SAC', 'Flipped plaintext bit', 'sac_plaintext/EBA-v2'), ('sac_key_0.npy', st['sac_key/EBA-v2']['n'], 'Key SAC', 'Flipped key bit', 'sac_key/EBA-v2')]):
    m = np.load(os.path.join(RES, fn)) / n - 0.5; lim = 4 * 0.5 / np.sqrt(n)
    im = a.imshow(m, cmap=cm, vmin=-lim, vmax=lim, interpolation='nearest'); a.grid(False)
    a.set_title(f"{ttl}\nn = {n:,}; max |p − 0.5| = {st[key]['max_dev']:.4f}", fontsize=8.5); a.set_xlabel('Ciphertext bit'); a.set_ylabel(yl)
    a.set_xticks([0, 32, 64, 96, 127]); a.set_yticks([0, 32, 64, 96, 127])
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03); cb.set_label('p − 0.5', fontsize=8); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); save(fig, 'fig_sac_heatmap')

# Fig 3: diffusion by number of rounds
R = list(range(1, 9)) + [16]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for cid in (EBA, BF):
    av = [st[f'rounds/{NAMES[cid]}/{r}']['avalanche_pct'] for r in R[:-1]]; dv = [st[f'rounds/{NAMES[cid]}/{r}']['sac_max_dev'] for r in R[:-1]]
    sty = dict(lw=2.4, marker='o', ms=6) if cid == EBA else dict(lw=1.4, ls=(0, (4, 2)), marker='s', ms=3.5)
    ax[0].plot(R[:-1], av, color=COL[cid], mec='white', mew=0.8, label=NAMES[cid], **sty)
    ax[1].plot(R[:-1], dv, color=COL[cid], mec='white', mew=0.8, label=NAMES[cid], **sty)
ax[0].axhline(50, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax[0].text(8, 47.5, 'ideal 50%', ha='right', va='top', fontsize=8, color=MUTED)
ax[0].set_title('Avalanche effect'); ax[0].set_xlabel('Rounds'); ax[0].set_ylabel('Ciphertext bits changed (%)'); ax[0].set_ylim(0, 55); ax[0].legend(frameon=False, fontsize=8, loc='lower right')
p95 = st['rounds/EBA-v2/8']['sac_h0_p95']
ax[1].axhline(p95, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax[1].text(8.2, 0.05, 'dashed: 95% bound of\nsampling noise', ha='right', fontsize=7.5, color=MUTED)
ax[1].set_yscale('log'); ax[1].set_title('Strict avalanche criterion'); ax[1].set_xlabel('Rounds'); ax[1].set_ylabel('max |p − 0.5| over all bit pairs'); ax[1].set_ylim(0.008, 0.8)
for a in ax: a.set_xticks(range(1, 9))
fig.tight_layout(); save(fig, 'fig_diffusion_by_round')

# Fig 4: software throughput in the common C harness
tm = json.load(open(os.path.join(RES, 'timing.json')))
fig, a = plt.subplots(figsize=(4.6, 2.6)); w = 0.26
for i, cid in enumerate((EBA, BF, AES)):
    v = [tm[NAMES[cid]]['throughput_enc_MBps'], tm[NAMES[cid]]['throughput_dec_MBps']]
    b = a.bar(np.arange(2) + (i - 1) * (w + 0.02), v, width=w, color=COL[cid], linewidth=0, label=NAMES[cid])
    for x, y in zip(np.arange(2) + (i - 1) * (w + 0.02), v): a.text(x, y + 6, f'{y:.0f}', ha='center', fontsize=8, color=INK)
a.set_xticks([0, 1]); a.set_xticklabels(['CBC encryption', 'CBC decryption']); a.set_ylabel('Throughput (MB/s)'); a.grid(axis='x', visible=False)
a.legend(frameon=False, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.2)); a.set_ylim(0, 470)
save(fig, 'fig_throughput')
print('figures written to', FIG)

# Fig 5: genuine / impostor score distributions and ROC (CASIA-IrisV1, enrol session 1, probe session 2)
if os.path.exists(os.path.join(RES, 'iris_scores.npz')):
    z = np.load(os.path.join(RES, 'iris_scores.npz')); ir = json.load(open(os.path.join(RES, 'iris.json')))['recognition_all108']
    hd, gen = z['hd'], z['genuine']; g, i = hd[gen], hd[~gen]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8)); bins = np.linspace(0.1, 0.56, 70)
    ax[0].hist(i, bins=bins, density=True, color=COL[BF], alpha=0.85, label=f'Impostor (n = {i.size:,})'); ax[0].hist(g, bins=bins, density=True, color=COL[EBA], alpha=0.85, label=f'Genuine (n = {g.size:,})')
    ax[0].axvline(ir['eer_threshold'], color=INK, lw=0.9, ls=(0, (3, 3))); ax[0].text(ir['eer_threshold'] - 0.006, ax[0].get_ylim()[1] * 0.62, f"EER threshold\n{ir['eer_threshold']:.3f}", ha='right', va='top', fontsize=7.5, color=MUTED)
    ax[0].set_xlabel('Masked Hamming distance'); ax[0].set_ylabel('Density'); ax[0].set_title(f"Score distributions (d′ = {ir['dprime']:.2f})"); ax[0].legend(frameon=False, fontsize=7.5, loc='upper left'); ax[0].grid(axis='x', visible=False)
    far, frr = z['far'], z['frr']; ok = far > 0
    ax[1].plot(far[ok], 1 - frr[ok], color=COL[EBA], lw=2); ax[1].set_xscale('log'); ax[1].set_xlim(1e-5, 1); ax[1].set_ylim(0.85, 1.003)
    ax[1].plot([ir['eer']], [1 - ir['eer']], 'o', color=INK, ms=5); ax[1].annotate(f"EER = {100*ir['eer']:.2f}%", (ir['eer'], 1 - ir['eer']), xytext=(8, -14), textcoords='offset points', fontsize=8, color=INK)
    ax[1].set_xlabel('False accept rate'); ax[1].set_ylabel('Genuine accept rate'); ax[1].set_title('ROC curve')
    fig.tight_layout(); save(fig, 'fig_iris_scores_roc')
