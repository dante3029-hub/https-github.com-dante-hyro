"""choch_st_1h.py -- variant: entry when Supertrend(10,3) AND structure agree (trigger = whichever flips second).
choch_entry_1h.py -- 19 Dec 2026 (Dante: 1h with CHoCH as the ENTRY too). CHoCH = market structure flips (first close
through the last confirmed 3-bar swing high in bearish structure -> bullish; mirror for bearish), same structure() as the
book. Long at the next open after a bullish CHoCH, short after a bearish one; exit at the next open after the opposite
CHoCH; stop = lowest low (highest high) of the 10 candles before entry. Cells: with / without the daily Supertrend
filter x with / without volume > 1.5x on the CHoCH candle. 25 coins (oi_data list), 1h, 2023-26, fees 0.085%/side,
20 random twins per trade (same side, same stop distance, same exit). Pass: t > 2.3 (4 cells), both halves > 0."""
import math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/tmp/rb")
from stocks_book import structure
import hist_test as HT
FEE = 0.00085; SPLIT = pd.Timestamp("2025-01-05"); rg = np.random.default_rng(19)
REPO = "/home/claude/https-github.com-dante-hyro"
coins = sorted(f.replace("_oi_1h.csv", "") for f in os.listdir(f"{REPO}/oi_data"))

def trade(o, h, l, ms, i, side, stop):
    n = len(o); k = i + 1
    if k >= n - 1: return None
    e = o[k]; risk = side * (e - stop)
    if not risk > 0: return None
    for j in range(k, n - 1):
        if (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop):
            px = min(stop, o[j]) if side > 0 else max(stop, o[j])
            return (side * (px - e) - 2 * FEE * e) / risk, j
        if ms[j] == -side:
            return (side * (o[j + 1] - e) - 2 * FEE * e) / risk, j + 1
    return None

rows = {c: [] for c in ("daily+vol", "daily", "vol", "none")}
for coin in coins:
    d = pd.read_csv(f"{REPO}/taker_data/{coin}_1h.csv", usecols=["open_time", "open", "high", "low", "close", "volume"])
    d.index = pd.to_datetime(d.open_time, unit="ms"); d = d[~d.index.duplicated()].sort_index().dropna()
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    ms = structure(h, l, c)
    stdir = HT.supertrend_dir(h, l, c, 10, 3.0)
    agree = np.where((ms == stdir) & np.isfinite(ms), ms, 0.0)
    dd = d.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    dst = pd.Series(HT.supertrend_dir(dd.high.to_numpy(), dd.low.to_numpy(), dd.close.to_numpy(), 10, 3.0), index=dd.index + pd.Timedelta("1D"))
    t = d.index + pd.Timedelta("1h"); daily = dst.reindex(dst.index.union(t)).ffill().reindex(t).to_numpy()
    vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    n = len(c); busy = {k: -1 for k in rows}
    for i in range(30, n - 2):
        if not (agree[i] != 0 and agree[i] != agree[i - 1]): continue
        side = int(agree[i]); volok = v[i] > 1.5 * vavg[i] if np.isfinite(vavg[i]) else False; dok = daily[i] == side
        stop = l[i - 9:i + 1].min() if side > 0 else h[i - 9:i + 1].max()
        for cell, ok in (("daily+vol", dok and volok), ("daily", dok), ("vol", volok), ("none", True)):
            if not ok or i <= busy[cell]: continue
            res = trade(o, h, l, ms, i, side, stop)
            if res is None: continue
            r, busy[cell] = res
            pct = abs(o[i + 1] - stop) / o[i + 1]; tw = []
            for s in rg.integers(30, n - 200, 20):
                tt = trade(o, h, l, ms, s, side, o[s + 1] * (1 - side * pct))
                if tt: tw.append(tt[0])
            rows[cell].append((d.index[i], r, np.mean(tw) if tw else np.nan))
print("1h Supertrend + CHoCH agree entry, CHoCH exit, 25 coins, 2023-26 (per trade in R, after fees)")
for cell, rr in rows.items():
    df = pd.DataFrame(rr, columns=["ts", "r", "tw"]).dropna()
    m = (df.r - df.tw).groupby(df.ts.dt.to_period("M")).mean(); t = m.mean() / (m.std() / math.sqrt(len(m)))
    h1, h2 = df[df.ts < SPLIT].r.mean(), df[df.ts >= SPLIT].r.mean()
    ok = t > 2.3 and h1 > 0 and h2 > 0
    print(f"  {cell:<10} {len(df):6d} trades ({len(df)/190:5.1f}/wk)  win {100*(df.r>0).mean():3.0f}%  avg {df.r.mean():+.3f}R  "
          f"random {df.tw.mean():+.3f}R  t {t:+.2f}  halves {h1:+.3f} / {h2:+.3f}  {'PASS' if ok else 'REJECT'}")
