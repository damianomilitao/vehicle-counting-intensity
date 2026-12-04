"""Inter-annotator agreement before adjudication (Table 3) and the timing offsets behind the tolerance rule.

The pairs are those formed for the adjudication: one-to-one matching (Hungarian algorithm) of the two lists
within 2 s (1.5 s for Video C) of the times shown by the annotation tool at that time, t_k = k/f with the
frame rates of core.FPS. Offsets and all other times are then computed from the decoded timestamps.
Writes results/agreement.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import V, E
from core import FPS, TS, T_end

rows = []; offs_all = []
for n in V:
    a = pd.read_csv(E + f'gt/{n}_A.csv'); b = pd.read_csv(E + f'gt/{n}_B.csv')
    T = T_end(n); ts = TS(n)
    a = a[ts[a.frame.values] < T].reset_index(drop=True); b = b[ts[b.frame.values] < T].reset_index(drop=True)
    tol = 1.5 if n == 'olaria_dia' else 2.0
    na, nb = a.frame.values / FPS[n], b.frame.values / FPS[n]          # times shown by the tool (pairing only)
    C = np.abs(na[:, None] - nb[None, :]); Cm = np.where(C <= tol, C, 1e6)
    r, c = linear_sum_assignment(Cm); ok = Cm[r, c] < 1e6; r, c = r[ok], c[ok]
    ta, tb = ts[a.frame.values], ts[b.frame.values]                     # decoded times
    off = tb[c] - ta[r]; offs_all += list(off)
    cls = (a['class'].values[r] == b['class'].values[c]).mean()
    g = pd.read_csv(E + f'gt/{n}_consensus.csv'); g = g[(g.t_s >= 0) & (g.t_s < T)]
    rows.append(dict(video=n, N_A=len(a), N_B=len(b), matched=len(r), only_A=len(a) - len(r), only_B=len(b) - len(r),
                     F1=2 * len(r) / (len(a) + len(b)), class_agree=cls, off_mean=off.mean(), off_sd=off.std(ddof=1),
                     N_gt=len(g), adjudicated=int((g.origin != 'agreed').sum())))
df = pd.DataFrame(rows); print(df.round(3).to_string())
offs = np.array(offs_all)
mad_sigma = 1.4826 * np.median(np.abs(offs - np.median(offs)))
print('pooled offsets: n', len(offs), 'mean', offs.mean().round(3), 'sd', offs.std(ddof=1).round(3),
      'MAD-sigma', mad_sigma.round(3), 'tau = 3 sigma =', (3 * mad_sigma).round(2))
df.to_csv(E + 'results/agreement.csv', index=False)
