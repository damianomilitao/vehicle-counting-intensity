"""Monte Carlo evaluation of the count over the test segment (Table 8, Supplementary Table S5).

For each test recording (proposed counter, global median, full resolution), M = 2000 trials:
  - parameters: one point of the calibration plateau (the grid points with the maximum calibration F1) is
    chosen with equal probability, and h and dt_min are then drawn uniformly within its grid cell (the values
    closer to that grid point than to the neighboring grid values; at the ends of the grid the half step to
    the neighbor is used on both sides);
  - ROI: trial j uses its own perturbed polygon (mc_signals.py), sigma_ROI = 2, 4 or 8 pixels.
Three experiments: parameters only (unperturbed ROI), ROI only (calibrated parameters), both.
The reference event list is fixed: it is not sampled. Disagreement between the annotators is reported
separately (inter-annotator count discrepancy, dataset_table.py).
Writes results/mc_trials.csv.gz (one row per trial) and results/montecarlo.csv (summaries).
The perturbed-ROI signals are read from the cache written by mc_signals.py (environment variable MC_CACHE),
which needs the recordings; without it, only the trials with the parameters varied are run.
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from core import E, TESTS, TB, split, sig_full, det_intensity, metrics_seg, pick, H_P, D_S

OUT = os.environ.get('RESULTS_DIR', E + 'results/')
CACHE = os.environ.get('MC_CACHE', E + 'mc_cache')
M = 2000


def cell(v, grid):
    """Interval of values closer to grid value v than to its neighbors."""
    i = grid.index(v)
    lo = (grid[i - 1] + v) / 2 if i > 0 else v - (grid[1] - grid[0]) / 2
    hi = (grid[i + 1] + v) / 2 if i < len(grid) - 1 else v + (grid[-1] - grid[-2]) / 2
    return lo, hi


def run(n, idx):
    rng = np.random.default_rng(1000 + idx)
    tb = TB(n); tc, T = split(n); I0 = sig_full(n)
    grid = list(itertools.product(H_P, D_S))
    sc = {k: metrics_seg(n, det_intensity(I0, tb, *k, 'global', (n, 'full')), 0, tc)['F1'] for k in grid}
    k0, fmax, pl = pick(sc)
    m0 = metrics_seg(n, det_intensity(I0, tb, *k0, 'global', (n, 'full')), tc, T)
    path = os.path.join(CACHE, f'{n}.npz')
    if os.path.exists(path):
        c = np.load(path); S, sig = c['S'], c['sigma']
        assert np.nanmax(np.abs(S[0] - I0[:S.shape[1]])) < 1e-3
    else:                       # without the recordings only the parameters can be varied
        print(f'{n}: no perturbed-ROI signals in {CACHE}; only the parameters are varied', flush=True)
        S, sig = None, None

    def draw():
        h, d = pl[rng.integers(len(pl))]
        return rng.uniform(*cell(h, H_P)), rng.uniform(*cell(d, D_S))

    def trial(s, h, d, exp, sg, j):
        s = np.where(np.isnan(s), np.nanmedian(s), s)
        m = metrics_seg(n, det_intensity(s, tb, h, d, 'global'), tc, T)
        return dict(video=n, experiment=exp, sigma_px=sg, trial=j, h=h, dt=d, N_det=m['N_det'], TP=m['TP'],
                    FP=m['FP'], FN=m['FN'], F1=m['F1'])

    rows = []
    for j in range(M):
        h, d = draw()
        rows.append(trial(I0, h, d, 'parameters', 0, j))
    for sg in ((2, 4, 8) if S is not None else ()):
        idx_s = np.flatnonzero(sig == sg)
        assert len(idx_s) == M
        for j, p in enumerate(idx_s):
            rows.append(trial(S[p].astype(float), *k0, 'ROI', sg, j))
        for j, p in enumerate(idx_s):
            h, d = draw()
            rows.append(trial(S[p].astype(float), h, d, 'parameters and ROI', sg, j))
    info = dict(video=n, N_gt=m0['N_gt'], h0=k0[0], dt0=k0[1], plateau_points=len(pl), N_det_cal=m0['N_det'],
                F1_cal=m0['F1'], bias_cal=m0['bias'])
    return rows, info


if __name__ == '__main__':
    allrows, summ = [], []
    for n in (sys.argv[1:] or TESTS):
        rows, info = run(n, TESTS.index(n))     # the seed depends on the recording, not on the order of the arguments
        allrows += rows
        df = pd.DataFrame(rows)
        for (exp, sg), g in df.groupby(['experiment', 'sigma_px']):
            N, F = g.N_det.values, g.F1.values
            summ.append(dict(**info, experiment=exp, sigma_px=sg, trials=len(g), N_mean=N.mean(), u_N=N.std(ddof=1),
                             N_lo=np.percentile(N, 2.5), N_hi=np.percentile(N, 97.5), F1_mean=F.mean(),
                             u_F1=F.std(ddof=1), F1_lo=np.percentile(F, 2.5), F1_hi=np.percentile(F, 97.5),
                             covers_N_gt=bool(np.percentile(N, 2.5) <= info['N_gt'] <= np.percentile(N, 97.5))))
        print(n, flush=True)
    pd.DataFrame(allrows).to_csv(OUT + 'mc_trials.csv.gz', index=False)
    s = pd.DataFrame(summ); s.to_csv(OUT + 'montecarlo.csv', index=False)
    print(s.round(2).to_string())
