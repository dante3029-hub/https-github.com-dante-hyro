"""picture_tests.py -- PRE-REGISTERED (17 Dec 2026, committed before running). Two strategies Dante sent, as written.
Data: 63 coins (taker_data 1h), Feb 2023 - Sep 2026. Fees 0.085% per side on every fill. Split 2025-01-05.
Control: every real trade gets 20 random twins (same coin, same side, random entry bar, same exit rules).

A. EMA 11 + VWAP day trade (claimed on MES futures; we have no MES data, so crypto 1h)
   VWAP restarts each UTC day. At a 1h close: LONG if EMA11 > VWAP and the candle closes above EMA11 after closing
   at/below it the candle before; SHORT mirror (EMA11 < VWAP, close crosses below). Enter next open.
   Exit at the next open after a close back through EMA11, or at the day's end. After one WINNING trade on a coin,
   no more trades on that coin that day.
B. Momentum swing (the picture, steps 1-6), long only, daily and 4h candles
   Trend: close > EMA50 and EMA20 > EMA50.
   B1 breakout: the 15 candles before were a consolidation (their high-low range <= 4 x ATR14, and their last-10
      average volume below the 20 before) and the candle closes above their high with volume > 1.5x the 20-candle
      average. Stop = the higher of the consolidation low and EMA50 (below support / 50 EMA).
   B2 pullback: the candle's low touches EMA20, it closes above EMA20 and above its open (confirmation).
      Stop = the lowest low of the last 5 candles (below the swing low).
   Both: enter next open; 50% off at +2R (partial profit at a key level), stop to break-even; the rest exits at the
   next open after a close below EMA20 (trail below the 20 EMA). One trade per coin at a time. Results in R.
VERDICT  each of A, B1-daily, B1-4h, B2-daily, B2-4h passes only if avg after fees > 0, beats its random twins with
   monthly t > 2.3 (5 tests), and both halves are positive.
"""
import math, os
import numpy as np, pandas as pd

FEE = 0.00085; SPLIT = pd.Timestamp("2025-01-05"); NTW = 20
rg = np.random.default_rng(1712)


def load():
    out = {}
    for f in sorted(os.listdir("taker_data")):
        if f.endswith("_1h.csv"):
            d = pd.read_csv(os.path.join("taker_data", f), usecols=["open_time", "open", "high", "low", "close", "volume"])
            d.index = pd.to_datetime(d.open_time, unit="ms"); d = d[~d.index.duplicated()].sort_index().drop(columns="open_time")
            out[f[:-7]] = d.dropna()
    return out


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


# ---------------------------------------------------------------- A: EMA 11 + VWAP
def vwap_trade(o, c, e11, day_end, i, side):
    """enter at open i+1; exit next open after a close through EMA11, or at the day's last candle. returns (ret, exit)"""
    n = len(c); k = i + 1
    if k >= n:
        return None
    px = o[k]
    for j in range(k, n):
        through = (c[j] < e11[j]) if side > 0 else (c[j] > e11[j])
        if through or day_end[j]:
            x = o[j + 1] if j + 1 < n else c[j]
            return side * (x / px - 1) - 2 * FEE, j + 1
    return side * (c[-1] / px - 1) - 2 * FEE, n


def run_A(data):
    rows = []
    for coin, d in data.items():
        o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        day = d.index.normalize(); tp = (h + l + c) / 3
        cum_pv = pd.Series(tp * v).groupby(day.values).cumsum().to_numpy(); cum_v = pd.Series(v).groupby(day.values).cumsum().to_numpy()
        vw = cum_pv / np.where(cum_v > 0, cum_v, np.nan); e11 = ema(c, 11)
        day_end = np.r_[day[1:] != day[:-1], True]
        n = len(c); i = 12; won_day = None
        while i < n - 1:
            if won_day is not None and day[i] == won_day:
                i += 1; continue
            side = 0
            if e11[i] > vw[i] and c[i] > e11[i] and c[i - 1] <= e11[i - 1]: side = 1
            elif e11[i] < vw[i] and c[i] < e11[i] and c[i - 1] >= e11[i - 1]: side = -1
            if side == 0 or day_end[i]:
                i += 1; continue
            res = vwap_trade(o, c, e11, day_end, i, side)
            if res is None:
                break
            r, xj = res
            tw = []
            for _ in range(NTW):
                q = int(rg.integers(12, n - 2)); t2 = vwap_trade(o, c, e11, day_end, q, side)
                if t2: tw.append(t2[0])
            rows.append((d.index[i], coin, r, np.mean(tw)))
            if r > 0: won_day = day[i]
            i = max(xj, i + 1)
    return pd.DataFrame(rows, columns=["ts", "coin", "r", "twin"])


# ---------------------------------------------------------------- B: momentum swing
def swing_trade(o, h, l, c, e20, i, stop0):
    n = len(c); k = i + 1
    if k >= n - 1:
        return None
    e = o[k]; risk = e - stop0
    if not (risk > 0):
        return None
    tp = e + 2 * risk; stop = stop0; size = 1.0; pnl = 0.0; fills = 1; got = False; ex = False
    for j in range(k, n):
        if ex:
            pnl += size * (o[j] - e); fills += 1
            return pnl / risk - fills * FEE * e / risk, j
        if l[j] <= stop:
            px = min(stop, o[j]); pnl += size * (px - e); fills += 1
            return pnl / risk - fills * FEE * e / risk, j
        if not got and h[j] >= tp:
            pnl += 0.5 * (tp - e); size = 0.5; got = True; fills += 1; stop = max(stop, e)
        if c[j] < e20[j]:
            ex = True
    pnl += size * (c[-1] - e); fills += 1
    return pnl / risk - fills * FEE * e / risk, n - 1


def run_B(data, tf, kind):
    rows = []
    for coin, d1 in data.items():
        d = d1 if tf == "1h" else d1.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        e20, e50 = ema(c, 20), ema(c, 50); A = atr(h, l, c)
        va20 = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
        n = len(c); i = 60; busy = -1
        while i < n - 1:
            if i <= busy or not (c[i] > e50[i] and e20[i] > e50[i]):
                i += 1; continue
            stop0 = np.nan
            if kind == "B1":
                hi, lo = h[i - 15:i].max(), l[i - 15:i].min()
                tight = (hi - lo) <= 4 * A[i - 1]
                vdry = v[i - 10:i].mean() < v[i - 30:i - 10].mean()
                if tight and vdry and c[i] > hi and v[i] > 1.5 * va20[i]:
                    stop0 = max(lo, e50[i])
            else:
                if l[i] <= e20[i] and c[i] > e20[i] and c[i] > o[i]:
                    stop0 = l[i - 4:i + 1].min()
            if not np.isfinite(stop0):
                i += 1; continue
            res = swing_trade(o, h, l, c, e20, i, stop0)
            if res is None:
                i += 1; continue
            r, xj = res
            pct = (c[i] - stop0) / c[i]; tw = []
            for _ in range(NTW):
                q = int(rg.integers(60, n - 2)); t2 = swing_trade(o, h, l, c, e20, q, c[q] * (1 - pct))
                if t2: tw.append(t2[0])
            rows.append((d.index[i], coin, r, np.mean(tw) if tw else np.nan))
            busy = xj; i = xj + 1
    return pd.DataFrame(rows, columns=["ts", "coin", "r", "twin"])


def report(label, df, unit):
    if df is None or not len(df):
        print(f"  {label}: no trades"); return
    df = df.dropna(); ex = df.r - df.twin
    m = ex.groupby(df.ts.dt.to_period("M")).mean(); t = m.mean() / (m.std() / math.sqrt(len(m))) if len(m) > 2 else 0
    h1, h2 = df[df.ts < SPLIT].r.mean(), df[df.ts >= SPLIT].r.mean()
    pf = df.r[df.r > 0].sum() / -df.r[df.r < 0].sum() if (df.r < 0).any() else np.inf
    weeks = (df.ts.max() - df.ts.min()).days / 7
    mul = 100 if unit == "%" else 1
    ok = df.r.mean() > 0 and t > 2.3 and h1 > 0 and h2 > 0
    print(f"  {label:<24} {len(df):6d} trades ({len(df)/weeks:5.1f}/wk)  win {100*(df.r>0).mean():3.0f}%  PF {pf:4.2f}  "
          f"avg {df.r.mean()*mul:+.3f}{unit}  random twins {df.twin.mean()*mul:+.3f}{unit}  t {t:+.2f}  "
          f"halves {h1*mul:+.3f} / {h2*mul:+.3f}  -> {'PASS' if ok else 'REJECT'}", flush=True)


if __name__ == "__main__":
    data = load()
    print(f"{len(data)} coins")
    print("\nA. EMA 11 + VWAP day trade, 1h (per trade, after fees)")
    report("A  EMA11 + VWAP", run_A(data), "%")
    print("\nB. Momentum swing from the picture, long only (per trade in R, after fees)")
    for kind, nm in (("B1", "breakout"), ("B2", "pullback to 20 EMA")):
        for tf in ("1D", "4h"):
            report(f"{kind} {nm} {tf}", run_B(data, tf, kind), "R")
