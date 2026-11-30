#!/usr/bin/env python3
"""hidden_div_grid.py -- hidden CVD divergence: EMA 25/50/100/200 x 1h/4h, all with
MACD(12,26,9) line > 0 for longs, < 0 for shorts. 8 cells, so the bar is monthly t > 2.5
(one-sided 5% after Bonferroni for 8), plus avg R > 0, beats random, both halves > 0.
Everything else identical to hidden_div.py."""
import zlib, numpy as np, pandas as pd
import of_flow as OF, short_risk as SR, level_bos as LB
K = 3
def setups(d, ema_n):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    cvd = d["delta"].cumsum().to_numpy(float)
    cs = d["close"]
    ema = cs.ewm(span=ema_n, adjust=False).mean().to_numpy()
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    n, out, lows, highs = len(c), [], [], []
    for t in range(2 * K, n - 1):
        p = t - K
        win_l, win_h = l[p - K:t + 1], h[p - K:t + 1]
        if t < 200: continue
        if l[p] == win_l.min() and (win_l == l[p]).sum() == 1:
            if lows and l[p] > lows[-1][1] and cvd[p] < lows[-1][2] and c[t] > ema[t] and macd[t] > 0:
                out.append((t + 1, 1, l[p]))
            lows.append((p, l[p], cvd[p]))
        if h[p] == win_h.max() and (win_h == h[p]).sum() == 1:
            if highs and h[p] < highs[-1][1] and cvd[p] > highs[-1][2] and c[t] < ema[t] and macd[t] < 0:
                out.append((t + 1, -1, h[p]))
            highs.append((p, h[p], cvd[p]))
    return out
def run(tf, ema_n, rg, data):
    LB.HOLD, rows = 48, []
    for coin, d in data.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        for eb, side, stop in setups(d, ema_n):
            res = LB.trade(o, h, l, c, eb, side, stop)
            if res: rows.append((d.index[eb], coin, side, res[0], res[1]))
    df = pd.DataFrame(rows, columns=["ts", "coin", "side", "pnl", "r"]).sort_values("ts")
    ctrl = []
    for _ in range(20):
        acc = []
        for coin, side, r in zip(df.coin, df.side, df.r):
            d = data[coin]; o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
            eb = int(rg.integers(200, len(c) - 50))
            res = LB.trade(o, h, l, c, eb, side, o[eb] * (1 - side * r))
            if res: acc.append(res[0] / res[1])
        ctrl.append(np.mean(acc))
    R = df.pnl / df.r; cm = float(np.mean(ctrl))
    mon = df.assign(R=R).groupby(df.ts.dt.to_period("M")).R.mean()
    t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon))); mid = df.ts.iloc[len(df) // 2]
    h1, h2 = R[df.ts < mid].mean(), R[df.ts >= mid].mean(); exc = R.mean() - cm
    ok = R.mean() > 0 and exc > 0 and t > 2.5 and h1 > 0 and h2 > 0
    print(f"  {tf}h EMA{ema_n:<4} {len(df):>6} trades  win {(R>0).mean()*100:3.0f}%  avg {R.mean():+.3f}R  random {cm:+.3f}R"
          f"  excess {exc:+.3f}R  t {t:+.2f}  {int((mon>0).sum())}/{len(mon)} mo  halves {h1:+.3f}/{h2:+.3f}  {'PASS' if ok else 'REJECT'}")
rg = np.random.default_rng(zlib.crc32(b"hidden_div_grid"))
print("\n  Hidden CVD divergence + EMA trend + MACD side filter -- 8 cells, bar t > 2.5\n")
for tf in (1, 4):
    data = {}
    for coin in SR.universe():
        d = OF.load_flow(coin, tf)
        if d is not None and len(d) >= 600: data[coin] = d
    for e in (25, 50, 100, 200): run(tf, e, rg, data)
