"""Express the annotations in decoded time (run once, after timestamps.py).

Each mark stores the index of the marked frame; its time t_s becomes the decoded timestamp of that frame
(it was k/f with the mean frame rate f). Each consensus event receives the frame indices of the marks it
was formed from (frame_A, frame_B; -1 if absent): the mean of the two marks for events marked by both
annotators (matched pairs and accepted class disagreements), the single mark otherwise (marks of only one
annotator accepted at adjudication, and the five cases in which the two annotators had marked two
different vehicles, kept as two events). The consensus time is then recomputed in decoded time.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import V, E

TOL = 6e-4   # consensus times were stored with three decimals

for n in V:
    ts = np.load(E + f'ts/{n}.npy')
    A = pd.read_csv(E + f'gt/{n}_A.csv'); B = pd.read_csv(E + f'gt/{n}_B.csv')
    C = pd.read_csv(E + f'gt/{n}_consensus.csv')
    if 'frame_A' in C.columns:
        print(n, 'already converted'); continue
    ta, fa = A.t_s.values, A.frame.values.astype(int)
    tb, fb = B.t_s.values, B.frame.values.astype(int)
    # one-to-one matching of the two lists, as when the consensus was formed (2 s; 1.5 s for Video C)
    tol = 1.5 if n == 'olaria_dia' else 2.0
    Cm = np.abs(ta[:, None] - tb[None, :]); Cm = np.where(Cm <= tol, Cm, 1e6)
    r, c = linear_sum_assignment(Cm); ok = Cm[r, c] < 1e6
    pairs = list(zip(r[ok], c[ok]))
    FA, FB = [], []
    for t, origin in zip(C.t_s.values, C.origin.values):
        ij = [(i, j) for i, j in pairs if abs(0.5 * (ta[i] + tb[j]) - t) < TOL]
        sa = np.flatnonzero(np.abs(ta - t) < TOL); sb = np.flatnonzero(np.abs(tb - t) < TOL)
        if origin == 'agreed' or (origin == 'adjudicated' and len(ij)):
            assert len(ij) == 1, (n, t, origin, ij)
            FA.append(fa[ij[0][0]]); FB.append(fb[ij[0][1]])
        else:
            assert len(sa) + len(sb) == 1, (n, t, origin, sa, sb)
            FA.append(fa[sa[0]] if len(sa) else -1); FB.append(fb[sb[0]] if len(sb) else -1)
    C['frame_A'] = FA; C['frame_B'] = FB
    old = C.t_s.values.copy()
    C['t_s'] = [round(float(np.mean([ts[x] for x in (p, q) if x >= 0])), 4) for p, q in zip(FA, FB)]
    A['t_s'] = np.round(ts[fa], 4); B['t_s'] = np.round(ts[fb], 4)
    A.to_csv(E + f'gt/{n}_A.csv', index=False); B.to_csv(E + f'gt/{n}_B.csv', index=False)
    C = C.sort_values('t_s')[['t_s', 'class', 'origin', 'frame_A', 'frame_B']]
    C.to_csv(E + f'gt/{n}_consensus.csv', index=False)
    print(n, len(C), 'events; pairs', int(((C.frame_A >= 0) & (C.frame_B >= 0)).sum()),
          '; max |decoded - nominal| %.3f s' % np.max(np.abs(np.sort(C.t_s.values) - np.sort(old))))
