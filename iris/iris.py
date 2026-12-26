"""
Iris recognition pipeline following Masek & Kovesi (2003):
segmentation (Canny edges + circular Hough transform; linear Hough for eyelids; intensity
threshold for eyelashes) -> Daugman rubber-sheet normalisation (20 x 240) -> 1D log-Gabor
phase encoding (20 x 480 = 9,600-bit template + 9,600-bit noise mask) -> masked Hamming
distance with +/-8 template shifts.
Documented deviations from Masek's code: (i) the pupil is located first and the iris-boundary
search is restricted to centres close to the pupil centre; (ii) specular reflections (grey level
>= REFLECTION_THRESHOLD) are inpainted before edge detection and marked as noise, which matters for
datasets whose pupils were not edited (e.g. CASIA-Iris-Interval).
"""
import numpy as np, cv2
from skimage.feature import canny
from skimage.transform import hough_circle, hough_line, hough_line_peaks

P_RADII = (28, 75); I_RADII = (80, 150)                  # pupil / iris radius ranges for 320x280 CASIA images
RADIAL, ANGULAR = 20, 240                                # normalised size
MIN_WAVELENGTH, SIGMA_ONF = 18, 0.5                      # log-Gabor parameters
EYELASH_THRESHOLD = 100                                  # grey levels below this (inside the iris) are eyelash noise
REFLECTION_THRESHOLD = 230                               # grey levels at or above this are specular reflections

def _hough_best(edges, radii, centre=None, tol=None):
    acc = hough_circle(edges, radii)                     # (len(radii), H, W)
    if centre is not None:
        yy, xx = np.ogrid[:edges.shape[0], :edges.shape[1]]
        acc = acc * (((yy - centre[0])**2 + (xx - centre[1])**2) <= tol**2)[None]
    k, y, x = np.unravel_index(np.argmax(acc), acc.shape)
    return int(y), int(x), int(radii[k]), float(acc[k, y, x])

def remove_reflections(img):
    refl = cv2.dilate((img >= REFLECTION_THRESHOLD).astype(np.uint8), np.ones((5, 5), np.uint8))
    clean = cv2.inpaint(img, refl, 5, cv2.INPAINT_TELEA) if refl.any() else img
    return clean, refl.astype(bool)

def segment(img):
    """returns (pupil (y, x, r), iris (y, x, r), noise mask of the image [True = occluded])"""
    clean, refl = remove_reflections(img)
    g = clean.astype(np.float64)
    # --- pupil: strong circular edge of the dark pupil disc
    e = canny(g, sigma=2.0, low_threshold=0.10 * 255 * 0.25, high_threshold=0.25 * 255 * 0.25)
    py, px, pr, _ = _hough_best(e, np.arange(P_RADII[0], P_RADII[1] + 1))
    # --- iris: vertical edges only (eyelids give horizontal edges), half resolution, centre near the pupil centre
    s = 0.5; small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), 2.0)
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3); gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.abs(gx) * (np.abs(gx) > 1.5 * np.abs(gy))
    yy, xx = np.ogrid[:small.shape[0], :small.shape[1]]
    d = np.sqrt((yy - py * s)**2 + (xx - px * s)**2)
    mag[d < (pr + 12) * s] = 0
    mag[np.broadcast_to(np.abs(yy - py * s) > 0.75 * I_RADII[0] * s, mag.shape)] = 0
    thr = np.percentile(mag[mag > 0], 80) if (mag > 0).any() else 0
    e2 = mag > thr
    radii = np.arange(int(I_RADII[0] * s), int(I_RADII[1] * s) + 1)
    iy, ix, ir, _ = _hough_best(e2, radii, centre=(py * s, px * s), tol=8 * s)
    iy, ix, ir = int(round(iy / s)), int(round(ix / s)), int(round(ir / s))
    # --- noise: eyelids (linear Hough above / below the pupil), eyelashes and reflections
    noise = np.zeros(img.shape, bool); H, W = img.shape
    top, bot, left, right = max(iy - ir, 0), min(iy + ir, H - 1), max(ix - ir, 0), min(ix + ir, W - 1)
    def eyelid(r0, r1, upper):
        if r1 - r0 < 8: return
        reg = cv2.GaussianBlur(g[r0:r1, left:right], (0, 0), 2.0)
        ey = np.abs(cv2.Sobel(reg, cv2.CV_64F, 0, 1, ksize=3)); ex = np.abs(cv2.Sobel(reg, cv2.CV_64F, 1, 0, ksize=3))
        m = ey * (ey > 1.5 * ex); pos = m[m > 0]
        if pos.size < 20: return
        ed = m > np.percentile(pos, 85)
        hsp, ang, dist = hough_line(ed, theta=np.deg2rad(np.arange(60, 121)))
        acc, th, rho = hough_line_peaks(hsp, ang, dist, num_peaks=1, threshold=0.5 * hsp.max())
        if len(acc) == 0 or acc[0] < 0.25 * (right - left): return
        xs = np.arange(reg.shape[1]); ys = (rho[0] - xs * np.cos(th[0])) / np.sin(th[0])
        ys = ys[(ys >= 0) & (ys < reg.shape[0])]
        if ys.size == 0: return
        if upper: noise[:r0 + int(ys.max()) + 1, :] = True
        else:     noise[r0 + int(ys.min()):, :] = True
    eyelid(top, max(py - pr, top), True)
    eyelid(min(py + pr, bot), bot, False)
    noise |= img < EYELASH_THRESHOLD
    noise |= refl
    return (py, px, pr), (iy, ix, ir), noise

def normalise(img, pupil, iris, noise):
    """Daugman rubber sheet (Masek's normaliseiris): polar array (RADIAL x ANGULAR) and its noise mask."""
    py, px, pr = pupil; iy, ix, ir = iris
    theta = np.linspace(0, 2 * np.pi, ANGULAR, endpoint=False)
    ox, oy = px - ix, py - iy
    sgn = -1.0 if ox <= 0 else 1.0
    if ox == 0 and oy > 0: sgn = 1.0
    a = float(ox**2 + oy**2); phi = np.pi / 2 if ox == 0 else np.arctan(oy / ox)
    b = sgn * np.cos(np.pi - phi - theta)
    r = np.sqrt(a) * b + np.sqrt(np.maximum(a * b**2 - (a - ir**2), 0)) - pr
    rmat = np.linspace(0, 1, RADIAL + 2)[1:-1, None] * r[None, :] + pr
    x = rmat * np.cos(theta)[None, :] + px; y = -rmat * np.sin(theta)[None, :] + py
    polar = cv2.remap(img.astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float64) / 255.0
    xi = np.round(x).astype(int); yi = np.round(y).astype(int)
    inside = (xi >= 0) & (xi < img.shape[1]) & (yi >= 0) & (yi < img.shape[0])
    pmask = ~inside; pmask[inside] = noise[yi[inside], xi[inside]]
    polar[pmask] = polar[~pmask].mean() if (~pmask).any() else 0.5
    return polar, pmask

def encode(polar, pmask):
    """1D log-Gabor phase quantisation (Masek's gaborconvolve + encode): 20 x 480 template and mask (True = invalid)."""
    n = polar.shape[1]; radius = np.arange(n // 2 + 1) / (n // 2) / 2.0; radius[0] = 1.0
    lg = np.zeros(n); lg[:n // 2 + 1] = np.exp(-(np.log(radius * MIN_WAVELENGTH))**2 / (2 * np.log(SIGMA_ONF)**2)); lg[0] = 0.0
    eo = np.fft.ifft(np.fft.fft(polar, axis=1) * lg[None, :], axis=1)
    tmpl = np.zeros((polar.shape[0], 2 * n), bool); mask = np.zeros_like(tmpl)
    tmpl[:, 0::2] = eo.real > 0; tmpl[:, 1::2] = eo.imag > 0
    bad = pmask | (np.abs(eo) < 1e-4); mask[:, 0::2] = bad; mask[:, 1::2] = bad
    return tmpl, mask

def extract(img):
    pupil, ir, noise = segment(img); polar, pmask = normalise(img, pupil, ir, noise); t, m = encode(polar, pmask)
    return dict(pupil=pupil, iris=ir, template=t, mask=m, valid_fraction=float(1 - m.mean()), noise=noise)

_POP = np.array([bin(i).count('1') for i in range(256)], np.uint8)
def _popcount_rows(a):
    """popcount summed over the last axis of a uint64 array"""
    if hasattr(np, 'bitwise_count'): return np.bitwise_count(a).sum(axis=-1, dtype=np.int64)
    return _POP[a.view(np.uint8)].sum(axis=-1, dtype=np.int64)

def hamming_matrix(T1, M1, T2, M2, shifts=8, chunk=64):
    """Masked fractional Hamming distance minimised over +/-shifts column shifts (2 bits each).
    T*, M*: bool arrays (n, 20, 480). Returns (n1, n2) float matrix; NaN where no valid bits overlap."""
    pack = lambda a: np.packbits(a.reshape(a.shape[0], -1), axis=1).view(np.uint64)
    V2, P2 = pack(~M2), pack(T2)
    out = np.empty((T1.shape[0], T2.shape[0]))
    shifted = [(pack(np.roll(T1, 2 * s, axis=2)), pack(~np.roll(M1, 2 * s, axis=2))) for s in range(-shifts, shifts + 1)]
    for a in range(0, T1.shape[0], chunk):
        best = np.full((min(chunk, T1.shape[0] - a), T2.shape[0]), np.inf)
        for P1, V1 in shifted:
            valid = V1[a:a + chunk, None, :] & V2[None, :, :]
            diff = (P1[a:a + chunk, None, :] ^ P2[None, :, :]) & valid
            nv = _popcount_rows(valid).astype(np.float64); nd = _popcount_rows(diff).astype(np.float64)
            best = np.minimum(best, np.where(nv > 0, nd / np.maximum(nv, 1), np.inf))
        out[a:a + chunk] = best
    out[np.isinf(out)] = np.nan
    return out
