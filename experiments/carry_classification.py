"""Carry the visual classification of the detection errors over to the decoded time base.

fail/errors.csv lists the errors of the proposed counter (global median, full resolution, test segments)
produced by analysis_extra.py. Each error is matched to the classified error of the previous evaluation
(fail/errors_classified.csv, times t = k/f) of the same recording and kind (FP or FN) after converting that
time to decoded time through the frame index; errors without a counterpart are written to
fail/errors_to_classify.csv for visual inspection (fail_montage.py) and their causes are then added to
fail/new_causes.csv. Writes fail/errors_classified.csv (decoded times).
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import E, FPS, TS

old = pd.read_csv(E + 'fail/errors_classified_previous.csv')
new = pd.read_csv(E + 'fail/errors.csv')
extra = pd.read_csv(E + 'fail/new_causes.csv') if os.path.exists(E + 'fail/new_causes.csv') else None
old['t_dec'] = [float(np.interp(t * FPS[v], np.arange(len(TS(v))), TS(v))) for v, t in zip(old.video, old.t)]
cause, name, src = [], [], []
used = set()
for i, r in new.iterrows():
    c = old[(old.video == r.video) & (old.kind == r.kind)]
    d = np.abs(c.t_dec.values - r.t)
    j = [k for k in np.argsort(d) if d[k] <= 0.35 and c.index[k] not in used]
    if j:
        k = c.index[j[0]]; used.add(k)
        cause.append(old.loc[k, 'cause']); name.append(old.loc[k, 'cause_name']); src.append('previous')
    elif extra is not None and ((extra.video == r.video) & (extra.kind == r.kind) & (np.abs(extra.t - r.t) < 0.01)).any():
        x = extra[(extra.video == r.video) & (extra.kind == r.kind) & (np.abs(extra.t - r.t) < 0.01)].iloc[0]
        cause.append(x.cause); name.append(x.cause_name); src.append('new inspection')
    else:
        cause.append(''); name.append(''); src.append('')
new['cause'] = cause; new['cause_name'] = name; new['classified_by'] = src
todo = new[new.cause == '']
todo.to_csv(E + 'fail/errors_to_classify.csv', index=False)
gone = old[~old.index.isin(used)]
print(len(new), 'errors;', (new.classified_by == 'previous').sum(), 'carried over;', len(todo), 'to classify;',
      len(gone), 'previous errors no longer present')
print(gone[['video', 'kind', 't', 'cause']].to_string())
if len(todo) == 0:
    new.to_csv(E + 'fail/errors_classified.csv', index=False)
