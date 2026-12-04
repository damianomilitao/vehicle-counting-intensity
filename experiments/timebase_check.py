"""Time base of the event times (Supplementary Section S3).

For every recording: number of evaluated frames, frame rate shown by the annotation tool (core.FPS), mean
frame rate from the decoded timestamps, duration of the evaluation interval in both time bases, largest
and final difference between t_k = k/f and the decoded timestamp, and largest gap between consecutive
frames. Then the main evaluation (tau = 1 s, per-recording calibration) is run with the decoded timestamps
(used for all results) and with t_k = k/f, and the pooled results of every method are compared.
Writes results/timebase.csv and results/timebase_effect.csv
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from core import E, TESTS, FPS, TS, K_eval, F_mean, Z

OUT = os.environ.get('RESULTS_DIR', E + 'results/')
rows = []
for n in ['A'] + TESTS:
    t = TS(n); K = K_eval(n); k = np.arange(K); d = k / FPS[n] - t[:K]
    core.BASE = 'decoded'; Td = core.T_end(n)
    core.BASE = 'nominal'; Tn = core.T_end(n)
    rows.append(dict(video=n, label=core.LABEL[n], frames=K, f_display=FPS[n], f_mean=F_mean(n), T_nominal=Tn,
                     T_decoded=Td, max_abs_diff_s=np.abs(d).max(), end_diff_s=d[-1],
                     max_gap_s=np.diff(t[:K]).max()))
core.BASE = 'decoded'
df = pd.DataFrame(rows); df.to_csv(OUT + 'timebase.csv', index=False); print(df.round(3).to_string())

import analysis_main as AM
res = {}
for base in ('decoded', 'nominal'):
    core.BASE = base
    d, _, _ = AM.run_main(1.0)
    res[base] = d
m = res['decoded'].merge(res['nominal'], on=['video', 'method'], suffixes=('_decoded', '_nominal'))
eff = []
for meth, g in m.groupby('method'):
    row = dict(method=meth)
    for b in ('decoded', 'nominal'):
        TP, FP, FN = g['TP_' + b].sum(), g['FP_' + b].sum(), g['FN_' + b].sum()
        row.update({'N_gt_' + b: g['N_gt_' + b].sum(), 'TP_' + b: TP, 'FP_' + b: FP, 'FN_' + b: FN,
                    'F1_' + b: 2 * TP / (2 * TP + FP + FN)})
    row['recordings_changed'] = int(((g.TP_decoded != g.TP_nominal) | (g.FP_decoded != g.FP_nominal) |
                                     (g.FN_decoded != g.FN_nominal)).sum())
    row['params_changed'] = int((g.param_decoded != g.param_nominal).sum())
    eff.append(row)
eff = pd.DataFrame(eff); eff.to_csv(OUT + 'timebase_effect.csv', index=False); print(eff.round(3).to_string())
