"""Stability of the resolution transition w* of the proposed counter (Section IV-D, Supplementary Section S2).

w* is the smallest processing width such that the pooled F1 of Videos C-I (1920 x 1080 frames, test segments,
area interpolation, global median, parameters calibrated at full resolution and kept fixed) stays within a
tolerance of its full-resolution value at every tested width >= w*. This script reports
  - w* for tolerances of 0.01, 0.02, 0.03 and 0.05,
  - a two-stage bootstrap of w* (recordings drawn with replacement, then 30-s blocks drawn within each
    test segment; the same blocks are used at every width, so the dependence between widths is kept),
    and the same bootstrap with the camera/site (C; D, E; F, G; H, I) as the first-stage unit,
  - w* with each recording left out and with each camera/site left out,
  - w* determined on the calibration segments, and the test F1 at that width,
  - the same quantities for frame differencing with its full-resolution parameters (w_star_fd), and the
    fraction of bootstrap samples in which w* of the proposed counter is below that of frame differencing.
Writes results/wstar.csv and results/wstar_bootstrap.csv
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from core import E, TB, Z, split, det_intensity, det_fd, calibrate, metrics_seg, H_P, D_S, H_FD

OUT = os.environ.get('RESULTS_DIR', E + 'results/')
REC = ['olaria_dia', 'olaria_tarde_chuva', 'olaria_noite', 'raul_tarde_chuva', 'raul_noite', 'S1', 'S2']
GROUPS = {'C': ['olaria_dia'], 'D,E': ['olaria_tarde_chuva', 'olaria_noite'],
          'F,G': ['raul_tarde_chuva', 'raul_noite'], 'H,I': ['S1', 'S2']}
TOLS = (0.01, 0.02, 0.03, 0.05)
L, NB = 30.0, 2000
rng = np.random.default_rng(20261205)


def items(n, d, a, b):
    m = metrics_seg(n, d, a, b)
    t = np.concatenate([m['g'][m['mg']], m['g'][~m['mg']], m['d'][~m['md']]])
    k = np.concatenate([np.zeros(m['mg'].sum(), int), np.ones((~m['mg']).sum(), int), np.full((~m['md']).sum(), 2)])
    return t, k                                   # k: 0 TP, 1 FN, 2 FP


# event items of every recording at every aspect-preserving width (fixed full-resolution parameters);
# IT/ITc: proposed counter (test/calibration segments), FT: frame differencing (test segments)
widths = None; IT = {}; ITc = {}; FT = {}
for n in REC:
    z = Z(n); tb = TB(n); tc, T = split(n)
    I0 = z['I_area'][0].astype(float)
    k0, _, _ = calibrate(n, lambda h, d: det_intensity(I0, tb, h, d, 'global'), list(itertools.product(H_P, D_S)), 0, tc)
    F0 = z['FD_area'][0].astype(float)
    kf, _, _ = calibrate(n, lambda h, d: det_fd(F0, tb, h, d), list(itertools.product(H_FD, D_S)), 0, tc)
    sel = [i for i, kd in enumerate(z['kinds']) if kd == 'p']
    w_n = [int(z['sizes'][i][0]) for i in sel]
    widths = w_n if widths is None else widths
    assert widths == w_n
    for i, si in enumerate(sel):
        s = z['I_area'][si].astype(float)
        s = np.where(np.isnan(s), np.nanmedian(s), s)
        d = det_intensity(s, tb, *k0, 'global')
        IT[(n, i)] = items(n, d, tc, T)
        ITc[(n, i)] = items(n, d, 0, tc)
        f = z['FD_area'][si].astype(float)
        FT[(n, i)] = items(n, det_fd(np.where(np.isnan(f), np.nanmedian(f), f), tb, *kf), tc, T)
widths = np.array(widths)


def counts(recs, it):
    """TP, FN, FP summed over recordings at every width: array (len(widths), 3)."""
    c = np.zeros((len(widths), 3))
    for n in recs:
        for i in range(len(widths)):
            c[i] += np.bincount(it[(n, i)][1], minlength=3)
    return c


def f1(c):
    tp, fn, fp = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / (2 * tp + fp + fn)


def wstar(F, tol):
    """Smallest width such that F >= F[0] - tol at every width >= it (widths in decreasing order)."""
    ok = F >= F[0] - tol
    j = len(F) if ok.all() else int(np.argmin(ok))
    return int(widths[j - 1])


rows = []
F = f1(counts(REC, IT)); FF = f1(counts(REC, FT))
for tol in TOLS:
    rows.append(dict(analysis='all recordings', left_out='', tol=tol, w_star=wstar(F, tol), F1_full=F[0],
                     w_star_fd=wstar(FF, tol), F1_full_fd=FF[0]))
for n in REC:
    keep = [x for x in REC if x != n]; Fn = f1(counts(keep, IT)); Gn = f1(counts(keep, FT))
    rows.append(dict(analysis='leave one recording out', left_out=core.LABEL[n], tol=0.02, w_star=wstar(Fn, 0.02),
                     F1_full=Fn[0], w_star_fd=wstar(Gn, 0.02), F1_full_fd=Gn[0]))
for g, mem in GROUPS.items():
    keep = [x for x in REC if x not in mem]; Fg = f1(counts(keep, IT)); Gg = f1(counts(keep, FT))
    rows.append(dict(analysis='leave one camera/site out', left_out=g, tol=0.02, w_star=wstar(Fg, 0.02),
                     F1_full=Fg[0], w_star_fd=wstar(Gg, 0.02), F1_full_fd=Gg[0]))
Fc = f1(counts(REC, ITc))
wc = wstar(Fc, 0.02); ic = int(np.flatnonzero(widths == wc)[0])
rows.append(dict(analysis='calibration segments', left_out='', tol=0.02, w_star=wc, F1_full=Fc[0],
                 F1_test_at_w=F[ic], F1_test_full=F[0]))


# all items of a recording, over all widths: times, kinds, width index
CAT = {}
for n in REC:
    for tag, src in (('p', IT), ('f', FT)):
        t = np.concatenate([src[(n, i)][0] for i in range(len(widths))])
        k = np.concatenate([src[(n, i)][1] for i in range(len(widths))])
        wi = np.concatenate([np.full(len(src[(n, i)][0]), i) for i in range(len(widths))])
        CAT[(n, tag)] = (t, wi * 3 + k)


def boot(first_stage):
    """Two-stage bootstrap of w*: first-stage units drawn with replacement, then 30-s blocks within each
    test segment (block starts drawn uniformly; the same blocks at every width)."""
    units = list(GROUPS.values()) if first_stage == 'camera/site' else [[n] for n in REC]
    out = []
    for _ in range(NB):
        c = {'p': np.zeros(len(widths) * 3), 'f': np.zeros(len(widths) * 3)}
        for u in rng.integers(0, len(units), len(units)):
            for n in units[u]:
                tc, T = split(n); nb = int(np.ceil((T - tc) / L)); st = rng.uniform(tc, max(tc, T - L), nb)
                for tag in ('p', 'f'):
                    t, code = CAT[(n, tag)]
                    mult = ((t[:, None] >= st[None, :]) & (t[:, None] < st[None, :] + L)).sum(1)
                    c[tag] += np.bincount(code, weights=mult, minlength=len(widths) * 3)
        Fb = f1(c['p'].reshape(-1, 3)); Gb = f1(c['f'].reshape(-1, 3))
        out.append([wstar(Fb, tol) for tol in TOLS] + [wstar(Gb, tol) for tol in TOLS] + [Fb[0]])
    return np.array(out)


brows = []
for fs in ('recording', 'camera/site'):
    b = boot(fs)
    nt = len(TOLS)
    for j, tol in enumerate(TOLS):
        brows.append(dict(first_stage=fs, tol=tol, w_median=np.median(b[:, j]), w_lo=np.percentile(b[:, j], 2.5),
                          w_hi=np.percentile(b[:, j], 97.5), w_fd_median=np.median(b[:, nt + j]),
                          w_fd_lo=np.percentile(b[:, nt + j], 2.5), w_fd_hi=np.percentile(b[:, nt + j], 97.5),
                          frac_prop_below_fd=(b[:, j] < b[:, nt + j]).mean(), frac_prop_le_fd=(b[:, j] <= b[:, nt + j]).mean(),
                          F1_full_lo=np.percentile(b[:, -1], 2.5), F1_full_hi=np.percentile(b[:, -1], 97.5)))
pd.DataFrame(rows).to_csv(OUT + 'wstar.csv', index=False)
pd.DataFrame(brows).to_csv(OUT + 'wstar_bootstrap.csv', index=False)
pd.DataFrame(dict(width=widths, F1_test=F, F1_cal=Fc, F1_test_fd=FF)).to_csv(OUT + 'wstar_curve.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string()); print(pd.DataFrame(brows).round(3).to_string())
