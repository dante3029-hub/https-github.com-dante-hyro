#!/usr/bin/env python3
"""math_indicator.py -- core of 'The Mathematical Indicator' (github.com/roan-maverick/tradingview-mathematical-indicator,
docs/SPECIFICATION.md). Our own port; none of their code is run. Fixed before running (5 Dec 2026).
  bias     yesterday's UTC daily candle direction AND the last closed 4H candle before the session agree -> that side
           only. Mixed days skipped (their tie-break uses daily levels: simplified out).
  windows  first hour of Asia 09:00 Tokyo, London 08:00 London, NYSE 09:30 New York (daylight saving handled);
           the breakout candle must close inside a window
  range    spec 5.1: k = 1..20 candles back, body top/bottom, >= 2 opposite candles, height >= 0.5 ATR, stop growing
           past 4 ATR, largest valid k
  breakout spec 5.2: bias colour, body >= 50% of its range, closes beyond the range, its range <= 50% of range height
  order    buy stop at the breakout high, stop loss at the breakout low (mirror for sells)
  fill     spec 5.3: up to 6 candles; dip = wick >= 0.1 ATR and >= 20% of the candle; a hit needs a dip first (or a dip
           in the same candle that opened below the order); close back inside the range or 6 candles -> cancel.
           Fill at max(open, order). Fill candle closing beyond the stop -> -1R on that candle.
  exits    A "1:1 only" (their option): 1R target or stop.  B: half at 1R + stop to entry; rest to 3R, or 'too fast'
           (>= 1.5R open and 3 straight closes in the trade's favour -> exit at close), or 96 bars (1 day).
  FIX (5 Dec, after the null only): entry moved to the NEXT open after the stop-order fill, resolved like the
           control (their fill-candle rule ignored stops hit inside that candle: +0.06-0.09R on fake prices)
  left out daily ceiling/floor block, clean zones, pullback mode (filters that only remove trades)
  costs    0.17% round trip in R; one trade at a time; max 2 trades per session
  control  20 random bars per trade, same coin/side/stop %, same exit, market entry
  data     15m, 25 coins, Feb 2025 - Aug 2026.  2 cells -> t > 2.2, halves > 0, avg > 0.  Null first."""
import sys, math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import of_flow as OF, setup_lab as S, ict_smt_wide as W
RT = 0.0017
def manage(o, h, l, c, i, side, e, stop, variant, fill_bar_rule=True):
    risk = (e - stop) * side
    if not (np.isfinite(e) and risk > 0): return None
    fee = RT * e / risk
    if fill_bar_rule and ((side > 0 and c[i] < stop) or (side < 0 and c[i] > stop)): return -1.0 - fee, i
    one = e + side * risk; tgt3 = e + side * 3 * risk; banked = 0.0; st = stop; n = len(c); run = 0
    end = min(i + 96, n - 1)
    for j in range(i + 1, end + 1):
        if (side > 0 and l[j] <= st) or (side < 0 and h[j] >= st):
            return banked + (0.5 if banked else 1.0) * side * (st - e) / risk - fee, j
        if banked == 0 and ((side > 0 and h[j] >= one) or (side < 0 and l[j] <= one)):
            if variant == "A": return 1.0 - fee, j
            banked = 0.5; st = e
        if banked and ((side > 0 and h[j] >= tgt3) or (side < 0 and l[j] <= tgt3)): return banked + 1.5 - fee, j
        run = run + 1 if side * (c[j] - c[j - 1]) > 0 else 0
        if variant == "B" and side * (c[j] - e) / risk >= 1.5 and run >= 3:
            return banked + (0.5 if banked else 1.0) * side * (c[j] - e) / risk - fee, j
    rest = 0.5 if banked else 1.0
    return banked + rest * side * (c[end] - e) / risk - fee, end
def windows(idx):
    u = idx.tz_localize("UTC"); w = np.zeros(len(idx), int)                      # session id (0 = none)
    for sid, tz, hh, mm in ((1, "Asia/Tokyo", 9, 0), (2, "Europe/London", 8, 0), (3, "America/New_York", 9, 30)):
        t = u.tz_convert(tz); mins = (t.hour * 60 + t.minute).to_numpy() - (hh * 60 + mm)
        inw = (mins >= 0) & (mins < 60) & (w == 0)
        w[inw] = sid
    return w
def setups(d):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); n = len(c)
    atr = S.atr14(h, l, c); win = windows(d.index)
    day = d.close.resample("1D").agg(["first", "last"]); ddir = np.sign(day["last"] - d.open.resample("1D").first())
    h4 = pd.DataFrame({"o": d.open.resample("4h").first(), "c": d.close.resample("4h").last()}); h4dir = np.sign(h4.c - h4.o)
    yd = ddir.shift(1).reindex(d.index.floor("1D")).to_numpy()
    p4 = h4dir.shift(1).reindex(d.index.floor("4h")).to_numpy()
    bias_cache = {}; sess_key = None; out = []; t = 21; free_from = 0; count = {}
    while t < n - 8:
        sid = win[t]
        if sid == 0 or not np.isfinite(atr[t]): t += 1; continue
        # session instance: frozen bias at its first candle
        start = t
        while start > 0 and win[start - 1] == sid: start -= 1
        if start not in bias_cache:
            bias_cache[start] = yd[start] if (np.isfinite(yd[start]) and yd[start] == p4[start] and yd[start] != 0) else 0
        side = bias_cache[start]
        if side == 0 or count.get(start, 0) >= 2 or t < free_from: t += 1; continue
        # range (largest valid k)
        best = None
        for k in range(1, 21):
            seg = slice(t - k, t); bt = np.maximum(o[seg], c[seg]).max(); bb = np.minimum(o[seg], c[seg]).min()
            if bt - bb > 4 * atr[t]: break
            opp = int(((c[seg] < o[seg]) if side > 0 else (c[seg] > o[seg])).sum())
            beyond = c[t] > bt if side > 0 else c[t] < bb
            if k >= 3 and opp >= 2 and bt - bb >= 0.5 * atr[t] and beyond: best = (bt, bb)
        if best is None: t += 1; continue
        top, bot = best; rng = h[t] - l[t]; body = abs(c[t] - o[t])
        if not ((c[t] > o[t]) if side > 0 else (c[t] < o[t])) or rng <= 0 or body < 0.5 * rng or rng > 0.5 * (top - bot):
            t += 1; continue
        order = h[t] if side > 0 else l[t]; stop = l[t] if side > 0 else h[t]; dip = False; fill = None
        for j in range(t + 1, min(t + 7, n - 1)):
            wick = (min(o[j], c[j]) - l[j]) if side > 0 else (h[j] - max(o[j], c[j]))
            wok = wick >= 0.1 * atr[j] and wick >= 0.2 * (h[j] - l[j])
            hit = h[j] >= order if side > 0 else l[j] <= order
            if hit:
                opened_before = o[j] < order if side > 0 else o[j] > order
                if dip or (wok and opened_before): fill = (j, max(o[j], order) if side > 0 else min(o[j], order))
                break
            if wok: dip = True
            if (c[j] < top) if side > 0 else (c[j] > bot): break
        if fill is None: t += 1; continue
        out.append((fill[0], side, fill[1], stop)); count[start] = count.get(start, 0) + 1
        free_from = fill[0] + 1                                                      # (exit bar applied in run)
        t = fill[0] + 1
    return out
def run(bars, variant, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); n = len(c); busy = -1
        for i, side, e, stop in setups(d):
            i += 1                                                   # FIX: market entry at the NEXT open after the fill
            if i <= busy or i >= n - 1 or not np.isfinite(o[i]): continue
            e = o[i]
            if (e - stop) * side <= 0: continue                     # already through the stop
            res = manage(o, h, l, c, i, side, e, stop, variant, fill_bar_rule=False)
            if res is None: continue
            r, busy = res; pct = abs(e - stop) / e; ctl = []
            for s in rg.integers(100, n - 100, n_ctrl):
                cr = manage(o, h, l, c, s, side, o[s], o[s] * (1 - side * pct), variant, fill_bar_rule=False)
                if cr is not None: ctl.append(cr[0])
            rows.append((d.index[i], side, r, np.mean(ctl), pct, busy - i, coin))
    df = pd.DataFrame(rows, columns=["ts", "side", "r", "ctrl", "pct", "bars", "coin"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]
    return df, t, df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean(), m
if __name__ == "__main__":
    bars = {}
    for c in OF.coins5():
        d = OF.load_flow5(c, 15)
        if d is not None and len(d) > 5000: bars[c] = d[["open", "high", "low", "close"]]
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL, 15m (must show |t| < 2)\n")
        for v in ("A", "B"):
            for w in range(2):
                df, t, *_ = run(S.fake_world(bars, 900 + w), v, np.random.default_rng(w), n_ctrl=10)
                print(f"  exit {v} fake {w+1}: {len(df):5d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261221)
    print(f"\n  The Mathematical Indicator (core) -- {len(bars)} coins, 15m, Feb 2025 - Aug 2026\n")
    for v, lab in (("A", "exit A: 1:1 only"), ("B", "exit B: half at 1R, BE, 3R")):
        df, t, h1, h2, m = run(bars, v, rg)
        print(S.line(lab, df, t, h1, h2, m, tmin=2.2))
        print(f"        median stop {df.pct.median()*100:.2f}% -> fees cost {(RT/df.pct).median():.2f}R per trade;  win before fees {(df.r + RT/df.pct > 0).mean()*100:.0f}%;"
              f"  avg BEFORE fees {(df.r + RT/df.pct).mean():+.3f}R")
