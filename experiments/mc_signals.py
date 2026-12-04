"""ROI signals of the perturbed ROIs of the Monte Carlo evaluation (requires the recordings).

For each test recording, M = 2000 perturbed copies of the ROI polygon are drawn for each standard deviation
sigma_ROI = 2, 4 and 8 pixels (independent Gaussian perturbation of every vertex coordinate at full
processing resolution), so that every Monte Carlo trial uses its own ROI. The ROI mean of every polygon is
computed for every frame exactly as for the detector (fullextract.py): area resampling of the grayscale frame
to the full processing resolution, polygon vertices rounded to pixel positions and rasterized with
cv2.fillPoly, and, for the smartphone recordings, the polygon mapped into each frame with the camera-motion
transform. Row sums are taken from per-row cumulative sums, and a polygon is rasterized again only when one
of its rounded vertices changes. Convex polygons inside the frame are rasterized all at once with polyfill.py,
which gives the pixels of cv2.fillPoly; a random sample of them is drawn with cv2.fillPoly in every frame and
compared, and the run stops at the first difference. The other polygons are drawn with cv2.fillPoly. Polygon 0
is the unperturbed ROI, used to check the computation against the released signal.
Writes <cache>/<name>.npz (polygons and signals; large, not part of the archive).
Usage: python mc_signals.py [name ...]   (cache directory: environment variable MC_CACHE)
"""
import os
import sys
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import paths, E
from tvic import video_info, target_size
from resample import weights
import core
from polyfill import rows_of, convex_quads

cv2.setNumThreads(1)
M = int(os.environ.get('MC_M', 2000))
SIGMAS = (2, 4, 8)
CACHE = os.environ.get('MC_CACHE', E + 'mc_cache')


def mapped(polys, A):
    """Polygons (n, v, 2) in normalized anchor coordinates -> current frame (A maps current -> anchor)."""
    if A is None:
        return polys
    Ai = np.linalg.inv(A)
    P = np.concatenate([polys, np.ones(polys.shape[:2] + (1,))], -1) @ Ai.T
    return P[..., :2] / P[..., 2:]


def runs_of(mask):
    """Horizontal runs of a binary mask: rows, start columns, end columns (exclusive)."""
    d = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rs, xs = np.nonzero(d == 1)
    re, xe = np.nonzero(d == -1)
    return rs, xs, xe


def job(n, seed=20261204):
    t0 = time.time()
    vid, roi, st, win, role = paths(n)
    info = video_info(vid); W, H = info['width'], info['height']
    As = np.load(st) if st else None
    w, h = target_size((W, H), 1280 if W >= 1280 else W)
    K = min(int(core.Z(n)['frames']), int(os.environ.get('MC_MAXFRAMES', 10**9)))
    rng = np.random.default_rng(seed)
    P0 = np.asarray(roi.polygon, float)
    polys = [P0[None]]
    for s in SIGMAS:
        polys.append(P0 + rng.normal(0, 1, (M,) + P0.shape) * [s / w, s / h])
    polys = np.concatenate(polys)
    sig_of = np.concatenate([[0], np.repeat(SIGMAS, M)])
    # processing-resolution window covering every polygon in every frame
    if As is not None:
        lo, hi = np.array([1., 1.]), np.array([0., 0.])
        for k in range(min(len(As), K)):
            q = mapped(polys, As[k]).reshape(-1, 2); lo = np.minimum(lo, q.min(0)); hi = np.maximum(hi, q.max(0))
    else:
        lo, hi = polys.reshape(-1, 2).min(0), polys.reshape(-1, 2).max(0)
    lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
    c0 = max(0, int(np.floor(lo[0] * w)) - 3); c1 = min(w, int(np.ceil(hi[0] * w)) + 4)
    r0 = max(0, int(np.floor(lo[1] * h)) - 3); r1 = min(h, int(np.ceil(hi[1] * h)) + 4)
    Wx = weights(W, w, 'area')[c0:c1]; Wy = weights(H, h, 'area')[r0:r1]
    xs0, xs1 = np.flatnonzero(Wx.any(0))[[0, -1]] + [0, 1]
    ys0, ys1 = np.flatnonzero(Wy.any(0))[[0, -1]] + [0, 1]
    WxT = np.ascontiguousarray(Wx[:, xs0:xs1].T.astype(np.float32))
    WyS = np.ascontiguousarray(Wy[:, ys0:ys1].astype(np.float32))
    nP = len(polys)
    # runs of each polygon stored in fixed slots (rows, start, end); unused slots are empty runs
    cap_r = 8
    R = np.zeros((nP, cap_r), np.int64); X0 = np.zeros((nP, cap_r), np.int64); X1 = np.zeros((nP, cap_r), np.int64)
    cnt = np.zeros(nP); Vprev = None; nchg = 0

    def raster(j, v):
        nonlocal R, X0, X1, cap_r
        x0, y0 = v.min(0); x1, y1 = v.max(0)
        canvas = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(canvas, [(v - [x0, y0]).astype(np.int32)], 1)
        cw = canvas.shape[1]
        first = canvas.argmax(1); last = cw - 1 - canvas[:, ::-1].argmax(1); cr = canvas.sum(1, dtype=np.int64)
        on = cr > 0
        if (cr[on] == (last - first + 1)[on]).all():   # one run per row (convex shapes)
            rr = np.flatnonzero(on); xa = first[on]; xb = last[on] + 1
        else:
            rr, xa, xb = runs_of(canvas)
        if len(rr) > cap_r:                       # enlarge the slots
            extra = len(rr) - cap_r + 8
            R = np.pad(R, ((0, 0), (0, extra))); X0 = np.pad(X0, ((0, 0), (0, extra))); X1 = np.pad(X1, ((0, 0), (0, extra)))
            cap_r += extra
        R[j] = 0; X0[j] = 0; X1[j] = 0
        R[j, :len(rr)] = rr + y0; X0[j, :len(rr)] = xa + x0; X1[j, :len(rr)] = xb + x0
        cnt[j] = (xb - xa).sum()

    Hw, Ww = r1 - r0, c1 - c0
    nfast = 0; nchecked = 0

    def raster_frame(j, v):
        """cv2.fillPoly on the whole processing frame (polygons that leave the frame), cropped to the window."""
        canvas = np.zeros((h, w), np.uint8)
        cv2.fillPoly(canvas, [(v + [c0, r0]).astype(np.int32)], 1)
        rr, xa, xb = runs_of(canvas[r0:r1, c0:c1])
        set_runs(j, rr, xa, xb)

    def set_runs(j, rr, xa, xb):
        nonlocal R, X0, X1, cap_r
        if len(rr) > cap_r:
            extra = len(rr) - cap_r + 8
            R = np.pad(R, ((0, 0), (0, extra))); X0 = np.pad(X0, ((0, 0), (0, extra))); X1 = np.pad(X1, ((0, 0), (0, extra)))
            cap_r += extra
        R[j] = 0; X0[j] = 0; X1[j] = 0
        R[j, :len(rr)] = rr; X0[j, :len(rr)] = xa; X1[j, :len(rr)] = xb
        cnt[j] = (xb - xa).sum()

    def raster_many(js, V, rng_check):
        """Convex polygons inside the frame, all at once (polyfill.py); a sample is checked with cv2.fillPoly."""
        nonlocal R, X0, X1, cap_r, nchecked
        for c in range(0, len(js), 1500):
            J = js[c:c + 1500]
            ymin, L, Rr = rows_of(V[J])
            Hc = L.shape[1]
            if Hc > cap_r:
                extra = Hc - cap_r + 8
                R = np.pad(R, ((0, 0), (0, extra))); X0 = np.pad(X0, ((0, 0), (0, extra))); X1 = np.pad(X1, ((0, 0), (0, extra)))
                cap_r += extra
            on = L <= Rr
            rows = ymin[:, None] + np.arange(Hc)[None, :]
            if on.any() and (rows[on].min() < 0 or rows[on].max() >= Hw or L[on].min() < 0 or Rr[on].max() >= Ww):
                raise RuntimeError('polygon outside the processing window')
            R[J] = 0; X0[J] = 0; X1[J] = 0
            R[J, :Hc] = np.where(on, rows, 0); X0[J, :Hc] = np.where(on, L, 0); X1[J, :Hc] = np.where(on, Rr + 1, 0)
            cnt[J] = np.where(on, Rr + 1 - L, 0).sum(1)
            for i in rng_check.choice(len(J), min(len(J), 20), replace=False):
                v = V[J[i]]; x0, y0 = v.min(0); x1, y1 = v.max(0)
                cv = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
                cv2.fillPoly(cv, [(v - [x0, y0]).astype(np.int32)], 1)
                em = np.zeros_like(cv)
                for r in np.flatnonzero(on[i]):
                    em[rows[i, r] - y0, L[i, r] - x0:Rr[i, r] + 1 - x0] = 1
                if not np.array_equal(cv, em):
                    raise RuntimeError(f'polyfill differs from cv2.fillPoly for polygon {J[i]}: {v.tolist()}')
                nchecked += 1

    rng_check = np.random.default_rng(seed + 1)
    out = np.empty((nP, K), np.float32)
    cap = cv2.VideoCapture(vid); k = 0
    while k < K:
        ok, fr = cap.read()
        if not ok:
            break
        A = As[min(k, len(As) - 1)] if As is not None else None
        if k == 0 or A is not None:
            V = np.round(mapped(polys, A) * [w, h]).astype(np.int64) - [c0, r0]
            changed = np.arange(nP) if Vprev is None else np.flatnonzero((V != Vprev).any(axis=(1, 2)))
            F = V[changed] + [c0, r0]
            inside = ((F >= 0) & (F < [w, h])).all(axis=(1, 2))
            fast = inside & convex_quads(V[changed]) if V.shape[1] == 4 else np.zeros(len(changed), bool)
            if fast.any():
                raster_many(changed[fast], V, rng_check)
            for j in changed[~fast & inside]:
                raster(j, V[j])
            for j in changed[~inside]:
                raster_frame(j, V[j])
            nchg += len(changed); nfast += int(fast.sum())
            Vprev = V
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        O = WyS @ g[ys0:ys1, xs0:xs1].astype(np.float32) @ WxT
        Pc = np.zeros((O.shape[0], O.shape[1] + 1)); np.cumsum(O, axis=1, out=Pc[:, 1:])
        with np.errstate(invalid='ignore', divide='ignore'):
            out[:, k] = (Pc[R, X1] - Pc[R, X0]).sum(1) / cnt
        k += 1
        if k % 1000 == 0:
            print(f'  {n}: {k} of {K} frames, {time.time() - t0:.0f} s', flush=True)
    cap.release()
    out = out[:, :k]
    ref = core.Z(n)['I_area'][0].astype(float)[:k]
    dmax = float(np.nanmax(np.abs(out[0] - ref)))
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, f'{n}.npz'), polys=polys, sigma=sig_of, S=out, check_max_abs_diff=dmax)
    return (n, k, nP, round(time.time() - t0), 'rasterizations per frame %.0f (polyfill %.0f, %d checked)' % (nchg / max(k, 1), nfast / max(k, 1), nchecked),
            'max |polygon 0 - released signal| = %.2e' % dmax)


if __name__ == '__main__':
    for n in (sys.argv[1:] or core.TESTS):
        print(job(n), flush=True)
