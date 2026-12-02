import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, hist_rebal as HR, event_audit as EA, short_risk as SR
cols = {}
for c in SR.universe():
    b = EA.load_bars(c, 1)
    if b is None: continue
    d = b.resample("1D").agg({"close": "last", "volume": "sum"}).dropna(); d["qv"] = d.close * d.volume; cols[c] = d
idx = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in cols.values()])))
PX = pd.DataFrame({k: v.close for k, v in cols.items()}).reindex(idx).to_numpy(float, copy=True)
QV = pd.DataFrame({k: v.qv for k, v in cols.items()}).reindex(idx).to_numpy(float, copy=True)
HR.COINS = list(cols); HR.report(idx, PX, QV, idx[45 + (len(idx) - 45) // 2], 45)
