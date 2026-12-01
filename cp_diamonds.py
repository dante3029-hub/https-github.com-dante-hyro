#!/usr/bin/env python3
"""cp_diamonds.py -- ChartPrime "Support and Resistance (High Volume Boxes)" hold diamonds. Pre-registered, one run.
  levels   pivot high/low on CLOSE with 20 bars each side (confirmed 20 bars later, as ta.pivothigh);
           kept only if the CONFIRMATION bar's signed volume passes the code's filter
           (Vol > highest(Vol/2.5, 2) for support, Vol < lowest(Vol/2.5, 2) for resistance);
           Vol = bar volume signed by candle colour (doji keeps the previous colour)
  green    sup_holds: low crosses OVER the current support level  -> long next open
  red      res_holds: high crosses UNDER the current resistance level -> short next open
           (signals at the bar they really fire: the chart's offset = -1 is not used)
  exit     10 bars or the opposite diamond; no stop; 0.17% round trip
  control  random entries, same coin, side and holding length
  verdict  excess > 0, monthly t > 2, both halves > 0. Cells: 6h and 12h, top 30, 2023-26"""
import zlib, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV
LB_P, HOLD, RT = 20, 10, 0.0017
def signals(d):
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(c); buy = True; vol = np.zeros(n)
    for i in range(n):
        if c[i] > o[i]: buy = True
        elif c[i] < o[i]: buy = False
        vol[i] = v[i] if buy else -v[i]
    vhi = pd.Series(vol / 2.5).rolling(2).max().to_numpy(); vlo = pd.Series(vol / 2.5).rolling(2).min().to_numpy()
    sup = res = np.nan; out = []
    for t in range(2 * LB_P + 1, n - 1):
        p = t - LB_P; w = c[p - LB_P:t + 1]
        if c[p] == w.min() and vol[t] > vhi[t]: sup = c[p]
        if c[p] == w.max() and vol[t] < vlo[t]: res = c[p]
        if np.isfinite(sup) and l[t - 1] <= sup < l[t]: out.append((t + 1, 1))
        if np.isfinite(res) and h[t - 1] >= res > h[t]: out.append((t + 1, -1))
    return out
def run(rule, rg):
    rows, pool = [], {}
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d1 = EA.load_bars(coin, 1)
        if d1 is None or "volume" not in d1: continue
        d = d1.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        if len(d) < 300: continue
        o, c = d.open.to_numpy(float), d.close.to_numpy(float)
        sig = sorted(signals(d)); i = 0
        while i < len(sig):
            eb, side = sig[i]
            ex = min(eb + HOLD - 1, len(c) - 1)
            nxt = [s for s in sig[i + 1:] if s[0] <= ex and s[1] == -side]
            if nxt: ex = nxt[0][0] - 1
            if ex > eb:
                rows.append((d.index[eb], coin, side, eb, ex, side * (c[ex] / o[eb] - 1) - RT))
            i += 1
            while i < len(sig) and sig[i][0] <= ex: i += 1
        pool[coin] = (o, c)
    df = pd.DataFrame(rows, columns=["ts", "coin", "side", "eb", "ex", "r"]).sort_values("ts")
    ctrl = []
    for _ in range(40):
        acc = []
        for coin, side, eb, ex in zip(df.coin, df.side, df.eb, df.ex):
            o, c = pool[coin]; hgt = ex - eb; s = int(rg.integers(50, len(c) - hgt - 1))
            acc.append(side * (c[s + hgt] / o[s] - 1) - RT)
        ctrl.append(np.mean(acc))
    cm = float(np.mean(ctrl)); mon = df.groupby(df.ts.dt.to_period("M")).r.mean()
    t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon))); mid = df.ts.iloc[len(df) // 2]
    h1, h2 = df.r[df.ts < mid].mean(), df.r[df.ts >= mid].mean(); exc = df.r.mean() - cm
    ok = exc > 0 and t > 2 and h1 > 0 and h2 > 0
    for s, lab in ((1, "green (long)"), (-1, "red (short)")):
        x = df[df.side == s]
        print(f"  {rule:>3} {lab:<13} {len(x):5d} trades  win {(x.r>0).mean()*100:3.0f}%  avg {x.r.mean()*100:+.2f}%")
    print(f"  {rule:>3} both          {len(df):5d} trades  avg {df.r.mean()*100:+.2f}%  random {cm*100:+.2f}%  excess {exc*100:+.2f}%"
          f"  monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)})  halves {h1*100:+.2f}% / {h2*100:+.2f}%  {'PASS' if ok else 'REJECT'}\n")
rg = np.random.default_rng(zlib.crc32(b"cp_diamonds"))
print("\n  ChartPrime S/R hold diamonds, real timing (top 30, 2023-26)\n")
run("12h", rg); run("6h", rg)
