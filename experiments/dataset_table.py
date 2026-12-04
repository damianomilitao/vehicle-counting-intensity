"""Data-set summary (Table 2) and inter-annotator count discrepancy.

For every recording: mean frame rate over the evaluated frames (decoded timestamps), frame size, evaluation interval, calibration/test split,
consensus count (whole interval and test segment), the counts of each annotator in the test
segment, the flow, the ROI size at full processing resolution, and
    d_ann = max(|N_A - N_gt|, |N_B - N_gt|)
the largest difference between the count of either annotator and the consensus count in the test segment.
It shows how far the independent counts differed from the consensus; it is not an uncertainty of N_gt,
because event-level disagreements can cancel in a count.
Writes results/table1_data.csv
"""
import numpy as np
import pandas as pd
from core import E, TESTS, Z, T_end, split, gt, ann, K_eval, F_mean
from common import V
from evaluation import load_events

rows = []
for n in ['A'] + TESTS:
    z = Z(n)
    win = V[n][3]
    T = T_end(n)
    a, b = (0.0, T) if n == 'A' else split(n)
    g = gt(n)
    def cnt(x):
        x = np.asarray(x, float)
        return int(((x >= a) & (x < b)).sum())
    NA = cnt(ann(n, 'A'))
    NB = cnt(ann(n, 'B'))
    Ng = cnt(g)
    sizes = z['sizes']
    w_full, h_full = (int(sizes[0][0]), int(sizes[0][1]))
    roi_px = int(np.asarray(z['roi_px'])[0])
    W, H = (848, 478) if n == 'B' else (1920, 1080)
    rows.append(dict(video=n, fps=F_mean(n), W=W, H=H, frames_eval=K_eval(n), T_eval=round(T, 1),
                     cal_s=round(a, 1), test_s=round(b - a, 1), N_gt=len(g), N_gt_test=Ng, N_A_test=NA, N_B_test=NB,
                     flow=int(round(3600 * len(g) / T)), roi_px=roi_px, roi_pct=100 * roi_px / (w_full * h_full),
                     full=f'{w_full}x{h_full}', d_ann=max(abs(NA - Ng), abs(NB - Ng))))
d = pd.DataFrame(rows)
d.to_csv(E + 'results/table1_data.csv', index=False)
print(d.to_string())
