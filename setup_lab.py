#!/usr/bin/env python3
"""setup_lab.py -- one shared, null-checked engine for the remaining setup tests (4 Dec 2026).
  candidates   cand_fn(o, h, l, c) -> list of (i, side, stop): enter at the OPEN of bar i (market), initial stop
  selection    sorted by entry bar, then one trade per coin at a time (exit bar of the chosen exit)
  exit "2R"    target 2R, 48 bars max, stop wins ties (ict_eqhl.resolve)
  exit "trail" no target, no time limit: hard initial stop intrabar; from the entry bar's close on, a trailing stop
               at (best close since entry) -/+ 3 x ATR14, never loosened, never looser than the initial stop;
               hit intrabar on later bars (fill at the trail, or the open if it gaps through)
  min_stop_atr optional: skip trades whose stop is closer than this many ATR14 (default 0 = off)
  costs        0.17% round trip, charged in R
  control      20 random bars per trade: same coin, side, initial stop %, same exit
  null         fake_world(): path-consistent random-walk bars (12 ticks per bar) with each coin's real volatility"""
import math, numpy as np, pandas as pd
import ict_eqhl as Q
RT = 0.0017
def atr14(h, l, c):
    pc = np.r_[np.nan, c[:-1]]
    return pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).ewm(alpha=1/14, adjust=False).mean().to_numpy()
def trail(o, h, l, c, atr, i, side, stop):
    """returns (R, exit_bar) or None"""
    e = o[i]; risk = (e - stop) * side
    if not (np.isfinite(e) and risk > 0): return None
    n = len(c); tr = stop; best = None
    for j in range(i, n):
        if j > i:                                             # trailing stop known from the previous close
            if side > 0 and l[j] <= tr: px = min(tr, o[j]); return side * (px - e) / risk - RT * e / risk, j
            if side < 0 and h[j] >= tr: px = max(tr, o[j]); return side * (px - e) / risk - RT * e / risk, j
        elif (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop):
            return -1.0 - RT * e / risk, j
        best = c[j] if best is None else (max(best, c[j]) if side > 0 else min(best, c[j]))
        if np.isfinite(atr[j]):
            cand = best - side * 3 * atr[j]
            tr = max(tr, cand) if side > 0 else min(tr, cand)
    return side * (c[n - 1] - e) / risk - RT * e / risk, n - 1
def two_r(o, h, l, c, atr, i, side, stop):
    r = Q.resolve(o, h, l, c, i, side, stop)
    if r is None: return None
    e = o[i]; risk = (e - stop) * side; tgt = e + side * 2 * risk; j1 = min(i + Q.MAXB, len(c))
    for j in range(i, j1):
        if (side > 0 and (l[j] <= stop or h[j] >= tgt)) or (side < 0 and (h[j] >= stop or l[j] <= tgt)): return r, j
    return r, j1 - 1
EXITS = {"2R": two_r, "trail": trail}
def evaluate(bars, cand_fn, exit_name, rg, n_ctrl=20, min_stop_atr=0.0):
    ex = EXITS[exit_name]; rows = []
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); n = len(c); A = atr14(h, l, c); busy = -1
        for i, side, stop in sorted(cand_fn(o, h, l, c), key=lambda x: x[0]):
            if i <= busy or i >= n - 1 or not (np.isfinite(o[i]) and np.isfinite(stop)) or (o[i] - stop) * side <= 0: continue
            if min_stop_atr and not (abs(o[i] - stop) >= min_stop_atr * A[i - 1]): continue    # stop too tight to trade
            res = ex(o, h, l, c, A, i, side, stop)
            if res is None: continue
            r, busy = res; pct = abs(o[i] - stop) / o[i]; ctl = []
            for s in rg.integers(60, n - 50, n_ctrl):
                cr = ex(o, h, l, c, A, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr[0])
            rows.append((d.index[i], side, r, np.mean(ctl), pct, busy - i))
    df = pd.DataFrame(rows, columns=["ts", "side", "r", "ctrl", "pct", "bars"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]
    return df, t, df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean(), m
def fake_world(real, seed):
    g = np.random.default_rng(seed); out = {}
    for coin, d in real.items():
        n = len(d); sig = np.log(d.close).diff().std()
        tick = 100 * np.exp(np.cumsum(g.normal(0, sig / math.sqrt(12), n * 12 + 1)))
        seg = np.lib.stride_tricks.sliding_window_view(tick, 13)[::12][:n]
        out[coin] = pd.DataFrame({"open": seg[:, 0], "high": seg.max(axis=1), "low": seg.min(axis=1), "close": seg[:, -1]}, index=d.index)
    return out
def line(label, df, t, h1, h2, m, tmin):
    ok = t > tmin and h1 > 0 and h2 > 0 and df.r.mean() > 0
    return (f"  {label:<22}{len(df):6d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R"
            f"  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  best {df.r.max():+.1f}R  hold {df.bars.median():.0f} bars  {'PASS' if ok else 'REJECT'}")
