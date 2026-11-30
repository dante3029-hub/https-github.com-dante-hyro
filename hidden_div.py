#!/usr/bin/env python3
"""hidden_div.py -- hidden CVD divergence, trend-continuation. Pre-registered, one run.
  data     real taker flow: delta = taker buys - taker sells per bar; CVD = running sum
  trend    close vs EMA200 on the signal bar (long only above, short only below)
  swings   3-bar pivots, usable only once confirmed (3 bars after the pivot)
  bull     confirmed swing low HIGHER than the previous confirmed swing low,
           CVD at it LOWER than CVD at that previous low, close > EMA200 -> long
  bear     swing high LOWER than previous, CVD at it HIGHER, close < EMA200 -> short
  entry    open of the bar after confirmation; stop just beyond the new swing
           (its low/high); 2R target or 48 bars; stop+target same bar = stop
  costs    0.17% round trip; 1R must exceed 0.51% or the trade is skipped
  control  random bars, same coin and side, same stop distance in %, same exits
  verdict  excess over random > 0, monthly t > 2, both halves > 0
  cells    1h and 4h, 63 coins, Feb 2023 - Sep 2026"""
import zlib, numpy as np, pandas as pd
import of_flow as OF, short_risk as SR, level_bos as LB
K, EMA = 3, 200
def setups(d):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    cvd = d["delta"].cumsum().to_numpy(float)
    ema = d["close"].ewm(span=EMA, adjust=False).mean().to_numpy()
    n, out = len(c), []
    lows, highs = [], []                      # confirmed pivots: (bar, price, cvd)
    for t in range(2 * K, n - 1):
        p = t - K                              # pivot candidate, confirmed now at t
        win_l, win_h = l[p - K:t + 1], h[p - K:t + 1]
        if t < EMA:
            continue
        if l[p] == win_l.min() and (win_l == l[p]).sum() == 1:
            if lows and l[p] > lows[-1][1] and cvd[p] < lows[-1][2] and c[t] > ema[t]:
                out.append((t + 1, 1, l[p]))
            lows.append((p, l[p], cvd[p]))
        if h[p] == win_h.max() and (win_h == h[p]).sum() == 1:
            if highs and h[p] < highs[-1][1] and cvd[p] > highs[-1][2] and c[t] < ema[t]:
                out.append((t + 1, -1, h[p]))
            highs.append((p, h[p], cvd[p]))
    return out
def run(tf, rg):
    LB.HOLD, rows, pool = 48, [], {}
    for coin in SR.universe():
        d = OF.load_flow(coin, tf)
        if d is None or len(d) < 600: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        for eb, side, stop in setups(d):
            res = LB.trade(o, h, l, c, eb, side, stop)
            if res: rows.append((d.index[eb], coin, side, res[0], res[1]))
        pool[coin] = (o, h, l, c)
    df = pd.DataFrame(rows, columns=["ts", "coin", "side", "pnl", "r"]).sort_values("ts")
    ctrl = []
    for _ in range(30):
        acc = []
        for coin, side, r in zip(df.coin, df.side, df.r):
            o, h, l, c = pool[coin]; eb = int(rg.integers(EMA, len(c) - 50))
            res = LB.trade(o, h, l, c, eb, side, o[eb] * (1 - side * r))
            if res: acc.append(res[0] / res[1])
        ctrl.append(np.mean(acc))
    R = df.pnl / df.r; cm = float(np.mean(ctrl))
    mon = df.assign(R=R).groupby(df.ts.dt.to_period("M")).R.mean()
    t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon))); mid = df.ts.iloc[len(df) // 2]
    h1, h2 = R[df.ts < mid].mean(), R[df.ts >= mid].mean(); exc = R.mean() - cm
    ok = exc > 0 and t > 2 and h1 > 0 and h2 > 0
    print(f"  {tf}h: {len(df)} trades ({(df.side>0).sum()} long / {(df.side<0).sum()} short)  win {(R>0).mean()*100:.0f}%"
          f"  median stop {df.r.median()*100:.2f}%  avg {R.mean():+.3f}R  random {cm:+.3f}R  excess {exc:+.3f}R")
    print(f"      monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)} months)  halves {h1:+.3f} / {h2:+.3f}"
          f"  long {R[df.side>0].mean():+.3f}  short {R[df.side<0].mean():+.3f}   verdict: {'PASS' if ok else 'REJECT'}")
rg = np.random.default_rng(zlib.crc32(b"hidden_div"))
print("\n  Hidden CVD divergence + EMA200 trend -- pre-registered\n")
for tf in (1, 4): run(tf, rg)
