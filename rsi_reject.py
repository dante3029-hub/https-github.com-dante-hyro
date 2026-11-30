#!/usr/bin/env python3
"""rsi_reject.py -- 12h downtrend pullback short on an RSI-50 rejection. Pre-registered, one run.
  bars     12h (from 1h), top 30 coins, Feb 2023 - Sep 2026
  arm      EMA20 < EMA50 and close < EMA20
  pullback after arming, RSI(14, Wilder) reaches 45-55 on a bar (still EMA20 < EMA50)
  trigger  the next bar: RSI falls (RSI[t] < RSI[t-1]) and closes below 50, close < EMA20
           -> short at the open of bar t+1
  stop     highest high since the setup armed; target 2R; exit by bar 30 (15 days)
  fills    stop+target same bar = stop; gaps fill at the open; 0.17% round trip; 1R > 0.51%
  control  random 12h bars on the same coin, short, same stop %, same exits
  verdict  avg R > 0, beats random, monthly t > 2, both halves > 0"""
import zlib, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, level_bos as LB
def rsi(c, n=14):
    d = np.diff(c, prepend=c[0]); up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au = pd.Series(up).ewm(alpha=1 / n, adjust=False).mean(); ad = pd.Series(dn).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + au / ad.replace(0, np.nan))).to_numpy()
def setups(d):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    e20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy(); e50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
    r = rsi(c); out, armed, hi, pulled = [], None, -np.inf, False
    for t in range(60, len(c) - 1):
        if e20[t] >= e50[t]:
            armed, pulled, hi = None, False, -np.inf; continue
        if armed is None:
            if c[t] < e20[t]: armed, hi, pulled = t, h[t], False
            continue
        hi = max(hi, h[t])
        if pulled and r[t] < r[t - 1] and r[t] < 50 and c[t] < e20[t]:
            out.append((t + 1, -1, hi)); armed, pulled, hi = None, False, -np.inf; continue
        if 45 <= r[t] <= 55: pulled = True
    return out
LB.HOLD, LB.TARGET_R = 30, 2.0
rg = np.random.default_rng(zlib.crc32(b"rsi_reject")); rows, pool = [], {}
for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
    d1 = EA.load_bars(coin, 1)
    if d1 is None: continue
    d = d1.resample("12h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(d) < 300: continue
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    for eb, side, stop in setups(d):
        res = LB.trade(o, h, l, c, eb, side, stop)
        if res: rows.append((d.index[eb], coin, res[0], res[1]))
    pool[coin] = (o, h, l, c)
df = pd.DataFrame(rows, columns=["ts", "coin", "pnl", "r"]).sort_values("ts")
ctrl = []
for _ in range(40):
    acc = []
    for coin, r in zip(df.coin, df.r):
        o, h, l, c = pool[coin]; eb = int(rg.integers(60, len(c) - 32))
        res = LB.trade(o, h, l, c, eb, -1, o[eb] * (1 + r))
        if res: acc.append(res[0] / res[1])
    ctrl.append(np.mean(acc))
R = df.pnl / df.r; cm = float(np.mean(ctrl))
mon = df.assign(R=R).groupby(df.ts.dt.to_period("M")).R.mean(); t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon)))
mid = df.ts.iloc[len(df) // 2]; h1, h2 = R[df.ts < mid].mean(), R[df.ts >= mid].mean()
ok = R.mean() > 0 and R.mean() > cm and t > 2 and h1 > 0 and h2 > 0
print(f"\n  12h downtrend + RSI-50 rejection short, 2R\n")
print(f"  {len(df)} trades  win {(R>0).mean()*100:.0f}%  median stop {df.r.median()*100:.2f}%  avg {R.mean():+.3f}R"
      f"  random short (same stop) {cm:+.3f}R  excess {R.mean()-cm:+.3f}R")
print(f"  monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)} months)  halves {h1:+.3f} / {h2:+.3f}   verdict: {'PASS' if ok else 'REJECT'}")
print(f"  by year: " + "  ".join(f"{y}:{g.mean():+.2f}R({len(g)})" for y, g in R.groupby(df.ts.dt.year)))
