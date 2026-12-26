"""Stack the per-dataset iris figures (CASIA-IrisV1 above CASIA-Iris-Interval) into single paper figures."""
import os, sys
from PIL import Image
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figs')
def stack(a, b, out, gap=30):
    A, B = Image.open(os.path.join(FIG, a)).convert('RGB'), Image.open(os.path.join(FIG, b)).convert('RGB')
    w = max(A.width, B.width); B = B.resize((w, round(B.height * w / B.width))) if B.width != w else B; A = A.resize((w, round(A.height * w / A.width))) if A.width != w else A
    im = Image.new('RGB', (w, A.height + gap + B.height), 'white'); im.paste(A, (0, 0)); im.paste(B, (0, A.height + gap)); im.save(os.path.join(FIG, out), dpi=(300, 300)); print('wrote', out)
need = ['fig_iris_scores_roc_IrisV1.png', 'fig_iris_scores_roc_IrisInterval.png', 'fig_segmentation_examples_IrisV1.png', 'fig_segmentation_examples_IrisInterval.png']
missing = [n for n in need if not os.path.exists(os.path.join(FIG, n))]
if missing: print('missing:', missing); sys.exit(0)
stack(need[0], need[1], 'fig_iris_scores_roc_both.png'); stack(need[2], need[3], 'fig_segmentation_examples_both.png')
