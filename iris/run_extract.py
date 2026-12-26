"""Extract templates and masks for every image of a dataset (parallel).  usage: run_extract.py <dataset root> [workers]"""
import sys, os, time, json, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iris, datasets
from common import OUT

def work(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    a = time.perf_counter(); pupil, ir, noise = iris.segment(img); b = time.perf_counter()
    polar, pmask = iris.normalise(img, pupil, ir, noise); c = time.perf_counter(); t, m = iris.encode(polar, pmask); d = time.perf_counter()
    return t, m, pupil, ir, (b - a, c - b, d - c), img.shape

if __name__ == '__main__':
    root = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    name, recs = datasets.index(root); tag = name.replace('CASIA-', '').replace('-', '')
    t0 = time.time()
    with Pool(workers) as p: res = p.map(work, [r['path'] for r in recs], chunksize=8)
    T = np.array([r[0] for r in res]); M = np.array([r[1] for r in res])
    meta = np.array([(*r[2], *r[3], 1 - r[1].mean()) for r in res])
    stage = np.array([r[4] for r in res])
    np.savez_compressed(os.path.join(OUT, f'templates_{tag}.npz'), templates=T, masks=M, meta=meta,
                        eyes=np.array([r['eye'] for r in recs]), sessions=np.array([r['session'] for r in recs]),
                        files=np.array([r['file'] for r in recs]), paths=np.array([r['path'] for r in recs]), stage_seconds=stage)
    shapes = sorted({r[5] for r in res})
    print(f'{name}: {len(recs)} images, {len(set(r["eye"] for r in recs))} eyes, image sizes {shapes}, '
          f'{time.time() - t0:.0f}s with {workers} workers; median stage times (ms) segment/normalise/encode: {np.round(1000 * np.median(stage, axis=0), 1)}; '
          f'mean valid bits {100 * meta[:, 6].mean():.1f}%, min {100 * meta[:, 6].min():.1f}%')
