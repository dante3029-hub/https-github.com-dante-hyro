#!/usr/bin/env python3
"""cp_breaks.py -- ChartPrime S/R box BREAKS on daily bars. Pre-registered, one run.
  levels as cp_diamonds.py (close pivots, 20 bars each side, confirmation-bar volume filter)
  box    resistance top = level + ATR(200); support bottom = level - ATR(200)  (ATR at the break bar)
  long   Break Res: low crosses OVER the resistance box top  -> long next open
  short  Break Sup: high crosses UNDER the support box bottom -> short next open
  exit   10 bars or the opposite break; no stop; 0.17% round trip
  control random entries, same coin, side and holding length; verdict as usual
  data   daily from 1h, top 30, 2023-26"""
import zlib, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, cp_diamonds as CD
def signals(d):
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(c); buy = True; vol = np.zeros(n)
    for i in range(n):
        if c[i] > o[i]: buy = True
        elif c[i] < o[i]: buy = False
        vol[i] = v[i] if buy else -v[i]
    pc = np.r_[np.nan, c[:-1]]; tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 200, adjust=False).mean().to_numpy()
    vhi = pd.Series(vol / 2.5).rolling(2).max().to_numpy(); vlo = pd.Series(vol / 2.5).rolling(2).min().to_numpy()
    sup = res = np.nan; supB = resT = np.nan; out = []; L = CD.LB_P
    for t in range(2 * L + 1, n - 1):
        p = t - L; w = c[p - L:t + 1]
        if c[p] == w.min() and vol[t] > vhi[t]: sup = c[p]; supB = sup - atr[t]
        if c[p] == w.max() and vol[t] < vlo[t]: res = c[p]; resT = res + atr[t]
        if np.isfinite(resT) and l[t - 1] <= resT < l[t]: out.append((t + 1, 1))
        if np.isfinite(supB) and h[t - 1] >= supB > h[t]: out.append((t + 1, -1))
    return out
CD.signals = signals
rg = np.random.default_rng(zlib.crc32(b"cp_breaks"))
print("\n  ChartPrime S/R box breaks, daily (top 30, 2023-26)\n")
CD.run("1D", rg)
