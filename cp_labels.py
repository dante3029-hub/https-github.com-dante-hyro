#!/usr/bin/env python3
"""cp_labels.py -- line-by-line port of the ChartPrime "SR Breaks and Retests" LABEL logic
(docs/sr_breaks.txt). Fixes the old port (hist_breaks.signals / cp_breaks.signals), which fired
on EVERY crossover. Pine only prints a label on the first break:
    res_is_sup := true on brekout_res, false on res_holds   (one global flag, as in Pine)
    "Break Res" label  if brekout_res and not res_is_sup[1]      (else it is a green diamond)
    "Break Sup" label  if brekout_sup and not sup_is_res[1]
    crossover(a, b)  = a > b and a[1] <= b[1]   (b is a series: the level can change bar to bar)
The label is DRAWN at bar_index[1] (one candle before the bar that triggers it); it is only known
at the close of the trigger bar, so a trade enters at the NEXT open.
labels(o,h,l,c,v) -> list of (entry_bar, side, kind); kind 'label' or 'diamond' (re-break)."""
import numpy as np, pandas as pd
LB = 20
def labels(o, h, l, c, v, keep_diamonds=False, marks=None):
    """marks: optional list; receives (entry_bar, 'red'|'green') for every diamond Pine plots"""
    n = len(c); buy = True; vol = np.zeros(n)
    for i in range(n):
        if np.isfinite(c[i]) and np.isfinite(o[i]):
            if c[i] > o[i]: buy = True
            elif c[i] < o[i]: buy = False
        vol[i] = (v[i] if buy else -v[i]) if np.isfinite(v[i]) else 0.0
    pc = np.r_[np.nan, c[:-1]]; tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 200, adjust=False, ignore_na=True).mean().to_numpy()
    vhi = pd.Series(vol / 2.5).rolling(2).max().to_numpy(); vlo = pd.Series(vol / 2.5).rolling(2).min().to_numpy()
    SUP = np.full(n, np.nan); SUP1 = SUP.copy(); RES = SUP.copy(); RES1 = SUP.copy()
    sup = sup1 = res = res1 = np.nan
    res_is_sup = sup_is_res = False          # Pine 'na' -> 'not na' is true, same as False here
    out = []
    for t in range(n):
        p = t - LB
        if p - LB >= 0:
            w = c[p - LB:t + 1]
            if np.all(np.isfinite(w)):
                if c[p] == w.min() and vol[t] > vhi[t]: sup = c[p]; sup1 = sup - atr[t]
                if c[p] == w.max() and vol[t] < vlo[t]: res = c[p]; res1 = res + atr[t]
        SUP[t], SUP1[t], RES[t], RES1[t] = sup, sup1, res, res1
        if t == 0: continue
        def xo(a, b): return np.isfinite(b[t]) and np.isfinite(b[t-1]) and a[t] > b[t] and a[t-1] <= b[t-1]
        def xu(a, b): return np.isfinite(b[t]) and np.isfinite(b[t-1]) and a[t] < b[t] and a[t-1] >= b[t-1]
        brk_res, res_holds = xo(l, RES1), xu(h, RES)
        sup_holds, brk_sup = xo(l, SUP), xu(h, SUP1)
        prev_ris, prev_sir = res_is_sup, sup_is_res
        if brk_res: res_is_sup = True
        elif res_holds: res_is_sup = False
        if brk_sup: sup_is_res = True
        elif sup_holds: sup_is_res = False
        if t + 1 < n and marks is not None:
            if res_holds or (brk_sup and prev_sir): marks.append((t + 1, "red"))
            if sup_holds or (brk_res and prev_ris): marks.append((t + 1, "green"))
        if t + 1 < n:
            if brk_res and not prev_ris: out.append((t + 1, 1, "label"))
            elif brk_res and keep_diamonds: out.append((t + 1, 1, "diamond"))
            if brk_sup and not prev_sir: out.append((t + 1, -1, "label"))
            elif brk_sup and keep_diamonds: out.append((t + 1, -1, "diamond"))
    return out
def signals(o, h, l, c, v):
    """drop-in for hist_breaks.signals: labels only, (entry_bar, side)"""
    return [(eb, s) for eb, s, _ in labels(o, h, l, c, v)]
if __name__ == "__main__":
    import sys, event_audit as EA
    for coin in sys.argv[1:] or ["ETH"]:
        d = EA.load_bars(coin, 1).resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        print(f"\n  {coin}: labels as drawn on the chart (one candle before the trigger) / trigger close / entry open")
        for eb, s, k in labels(o, h, l, c, v, keep_diamonds=True):
            if k == "label":
                print(f"   {'Break Res' if s > 0 else 'Break Sup'}  drawn {d.index[eb-2].date()}  trigger {d.index[eb-1].date()}  enter {d.index[eb].date()} @ {o[eb]:.4g}")
