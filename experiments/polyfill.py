"""Pixel mask of convex polygons with integer vertices, computed for many polygons at once.

The result is the same set of pixels that cv2.fillPoly (shift 0, LINE_8) draws: the scanline fill of
FillEdgeCollection (edges in 16.16 fixed point, span from the ceiling of the left edge to the floor of the
right edge, the last row of each edge excluded) together with the outline drawn by Line (8-connected
LineIterator, from left to right). It is used by mc_signals.py, where thousands of perturbed ROI polygons are
mapped into every frame of the smartphone recordings; mc_signals.py checks it against cv2.fillPoly while it
runs. Running this file compares it with cv2.fillPoly on random quadrilaterals.
"""
import numpy as np

FP = 65536
BIG = np.int64(1) << 40


def cdiv(a, b):
    """C integer division (truncation toward zero), b != 0."""
    q = np.abs(a) // np.abs(b)
    return np.where((a < 0) ^ (b < 0), -q, q)


def ceil_div(a, b):
    """ceil(a / b) for b > 0."""
    return -((-a) // b)


def convex_quads(V):
    """True for strictly convex quadrilaterals (all turns of the same sign, none zero)."""
    E = np.roll(V, -1, axis=1) - V
    E2 = np.roll(E, -1, axis=1)
    c = E[..., 0] * E2[..., 1] - E[..., 1] * E2[..., 0]
    return (c > 0).all(1) | (c < 0).all(1)


def rows_of(V):
    """V: (n, nv, 2) integer vertices of convex polygons. Returns ymin (n,) and L, R (n, Hc): first and last
    filled column of every row from ymin (L > R on rows below a shorter polygon)."""
    V = np.asarray(V, np.int64)
    n, nv, _ = V.shape
    org = V.min(1)                                              # local coordinates keep the numbers small
    V = (V - org[:, None, :]).astype(np.int32)
    Hc = int(V[:, :, 1].max()) + 1
    yy = np.arange(Hc, dtype=np.int32)[None, None, :]           # (1, 1, Hc)
    P0 = np.roll(V, 1, axis=1)                                  # edge i: v[i-1] -> v[i]
    x0, y0 = P0[..., 0], P0[..., 1]
    x1, y1 = V[..., 0], V[..., 1]
    # ---- scanline fill (FillEdgeCollection)
    nonh = y0 != y1
    num = (x1 - x0).astype(np.int64) * FP
    den = np.where(nonh, y1 - y0, 1).astype(np.int64)
    dxfp = np.where(nonh, cdiv(num, den), 0).astype(np.int64)
    t0 = y0 < y1
    ytop = np.where(t0, y0, y1)[..., None]
    ybot = np.where(t0, y1, y0)[..., None]
    xtop = (np.where(t0, x0, x1).astype(np.int64) * FP)[..., None]
    act = nonh[..., None] & (yy >= ytop) & (yy < ybot)
    xfp = xtop + (yy - ytop) * dxfp[..., None]                  # int64
    big = np.int64(1) << 40
    L = ((np.where(act, xfp, big).min(1) + FP - 1) >> 16)
    R = (np.where(act, xfp, -big).max(1) >> 16)
    # ---- outline (Line: LineIterator, connectivity 8, from left to right)
    sw = x0 > x1
    xa = np.where(sw, x1, x0)[..., None]; ya = np.where(sw, y1, y0)[..., None]
    xb = np.where(sw, x0, x1)[..., None]; yb = np.where(sw, y0, y1)[..., None]
    dx = xb - xa
    dy = yb - ya
    D = np.abs(dy)
    j = np.where(dy < 0, ya - yy, yy - ya)                       # row offset along the line
    on = (j >= 0) & (j <= D)
    Dz = np.maximum(D, 1)
    # x-major lines: pixels i_min..i_max of row j, with i_min(j) = ceil((2 dx j - dx + 1) / (2 D)) for j > 0
    c = -((-(2 * dx * j - dx + 1)) // (2 * Dz))
    imin = np.where(j <= 0, 0, c)
    c1 = -((-(2 * dx * (j + 1) - dx + 1)) // (2 * Dz))
    imax = np.where(j >= D, dx, c1 - 1)
    imin = np.where(D == 0, 0, imin)
    imax = np.where(D == 0, dx, imax)
    # y-major lines: one pixel per row
    xy = xa + (2 * dx * j + D - 1) // (2 * Dz)
    xmaj = dx >= D
    emin = np.where(xmaj, xa + imin, xy)
    emax = np.where(xmaj, xa + imax, xy)
    L = np.minimum(L, np.where(on, emin, 1 << 30).min(1))
    R = np.maximum(R, np.where(on, emax, -(1 << 30)).max(1))
    return org[:, 1], L + org[:, :1], R + org[:, :1]


if __name__ == '__main__':
    import cv2
    rng = np.random.default_rng(1)
    bad = 0; tested = 0
    for trial in range(4000):
        base = rng.integers(20, 300, 2)
        sz = rng.integers(3, 160, 2)
        P = np.array([[0, 0], [sz[0], 0], [sz[0], sz[1]], [0, sz[1]]], float) + base
        P += rng.normal(0, rng.choice([1, 3, 8, 20]), P.shape)
        if rng.random() < 0.5:
            P = P[::-1]
        V = np.round(P).astype(np.int64)[None]
        V = np.maximum(V, 0)
        if not convex_quads(V)[0]:
            continue
        tested += 1
        ymin, L, R = rows_of(V)
        canvas = np.zeros((V[0, :, 1].max() + 5, V[0, :, 0].max() + 5), np.uint8)
        cv2.fillPoly(canvas, [V[0].astype(np.int32)], 1)
        ref = np.zeros_like(canvas)
        for r in range(L.shape[1]):
            if L[0, r] <= R[0, r]:
                ref[ymin[0] + r, L[0, r]:R[0, r] + 1] = 1
        if not np.array_equal(ref, canvas):
            bad += 1
            if bad <= 3:
                d = np.argwhere(ref != canvas)
                print('mismatch', V[0].tolist(), 'n diff', len(d), d[:5].tolist())
    print('tested', tested, 'mismatches', bad)
