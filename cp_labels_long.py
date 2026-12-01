"""Break Res LONGS only, corrected labels, hist_breaks rules (exit 10 days or a Break Sup label, no stop),
top 30, 2023-26; plus per-trade list summary."""
import numpy as np, pandas as pd
import cp_labels as CL, breaks_chand as BC, event_audit as EA, short_risk as SR, fvg_revisit as FV
RT = 0.0017; rows, pool = [], {}
for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
    d = EA.load_bars(coin, 1).resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    sig = sorted(CL.signals(o, h, l, c, v)); busy = -1
    for i, (eb, s) in enumerate(sig):
        if s < 0 or eb <= busy: continue
        ex = min(eb + 9, len(c) - 1)
        nx = [e for e, s2 in sig[i+1:] if s2 < 0 and e <= ex]
        if nx: ex = nx[0] - 1
        if ex > eb: rows.append((d.index[eb], coin, 1, eb, ex, c[ex] / o[eb] - 1 - RT)); busy = ex
    pool[coin] = (o, c)
BC.evaluate(rows, pool, None, "Break Res LONGS, corrected labels, exit 10 days or Break Sup, top 30 2023-26")
