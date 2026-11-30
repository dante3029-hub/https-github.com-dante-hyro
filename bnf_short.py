#!/usr/bin/env python3
"""bnf_short.py -- BNF in reverse: short the over-extension. Pre-registered, one run.
  signal  daily close >= X% ABOVE its 25-day SMA (X = 20% and 30%)
  entry   short at next day's open; one position per coin
  exit    first close back at/below the SMA, or the close of day 10. No stop.
  costs   0.17% round trip (funding not modelled)
  control random short entries, same coin, same holding length
  verdict excess over random > 0, monthly t > 2, both halves > 0
  data    1h bars -> daily, 63 coins, Feb 2023 - Sep 2026 (survivorship: listed coins only)"""
import zlib, numpy as np, pandas as pd
import bnf_dip as BD, event_audit as EA, short_risk as SR
def trades(d, th):
    o, c = d.open.values, d.close.values
    sma = pd.Series(c).rolling(25).mean().values
    out, t, n = [], 25, len(c)
    while t < n - 1:
        if np.isfinite(sma[t]) and c[t] >= sma[t] * (1 + th):
            eb = t + 1; ex = min(eb + 9, n - 1)
            for j in range(eb, ex + 1):
                if c[j] <= sma[j]: ex = j; break
            out.append((eb, ex, -(c[ex] / o[eb] - 1) - 0.0017)); t = ex + 1; continue
        t += 1
    return out
rg = np.random.default_rng(zlib.crc32(b"bnf_short"))
data = {}
for coin in SR.universe():
    d1 = EA.load_bars(coin, 1)
    if d1 is not None:
        d = BD.daily(d1)
        if len(d) > 100: data[coin] = d
print(f"\n  BNF reversed (short the spike) -- {len(data)} coins, daily\n")
for th in (0.20, 0.30):
    rows = [(d.index[eb], k, eb, ex, r) for k, d in data.items() for eb, ex, r in trades(d, th)]
    df = pd.DataFrame(rows, columns=["ts", "coin", "eb", "ex", "r"]).sort_values("ts")
    ctrl = []
    for _ in range(40):
        acc = []
        for k, eb, ex in zip(df.coin, df.eb, df.ex):
            d = data[k]; h = ex - eb; s = int(rg.integers(25, len(d) - h - 1))
            acc.append(-(d.close.values[s + h] / d.open.values[s] - 1) - 0.0017)
        ctrl.append(np.mean(acc))
    cm = np.mean(ctrl); mon = df.groupby(df.ts.dt.to_period("M")).r.mean()
    t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon))); mid = df.ts.iloc[len(df) // 2]
    h1, h2 = df.r[df.ts < mid].mean(), df.r[df.ts >= mid].mean(); exc = df.r.mean() - cm
    ok = exc > 0 and t > 2 and h1 > 0 and h2 > 0
    print(f"  {int(th*100)}% above SMA25: {len(df)} trades  win {(df.r>0).mean()*100:.0f}%  avg {df.r.mean()*100:+.2f}%"
          f"  random short {cm*100:+.2f}%  excess {exc*100:+.2f}%  worst {df.r.min()*100:+.0f}%")
    print(f"     monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)} months)  halves {h1*100:+.2f}% / {h2*100:+.2f}%  verdict: {'PASS' if ok else 'REJECT'}\n")
