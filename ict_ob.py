#!/usr/bin/env python3
"""ict_ob.py -- ICT order blocks (Dante, 4 Dec 2026). Fixed before running.
  BOS      close above the latest CONFIRMED swing high (3-bar swings, level_bos.swings) after a close at/below it
  OB       the last down candle (close < open) in the 20 bars before the BOS bar; zone = its high..low
           (bearish: last up candle before a close below the latest confirmed swing low)
  A FORM   long at the next open after the BOS bar; stop = OB low
  B REVISIT first bar after the BOS whose low reaches the OB high, within 100 bars: long at the OB high
           (or that bar's open if it opens below it); stop = OB low; if the fill bar also trades
           through the stop it counts as a loss; target checked from the next bar
  trade    2R target, 48 bars max, 0.17% round trip in R
  control  20 random bars per trade, same coin, side and stop %, market entry
  FIXED 4 Dec (2): candidate trades sorted by ENTRY bar before the one-trade-per-coin rule (selection leak).
  FIXED 4 Dec after Dante queried the trade count: each swing level breaks only once (17% were repeats),
           and one trade per coin at a time (setups during an open trade are skipped)
  bars     1h, 4h, 12h; top 30; 2023-26.  6 cells -> pass needs monthly t > 2.5 and both halves > 0"""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, ict_eqhl as Q, level_bos as LB
def limit_resolve(o, h, l, c, i, side, entry, stop):
    risk = (entry - stop) * side
    if not (risk > 0): return None
    if (side > 0 and l[i] <= stop) or (side < 0 and h[i] >= stop): return -1.0 - Q.RT * entry / risk
    tgt = entry + side * Q.TR * risk; j0, j1 = i + 1, min(i + Q.MAXB, len(c))
    if j0 >= j1: return None
    hh, ll = h[j0:j1], l[j0:j1]
    hs = np.flatnonzero(ll <= stop) if side > 0 else np.flatnonzero(hh >= stop)
    ht = np.flatnonzero(hh >= tgt) if side > 0 else np.flatnonzero(ll <= tgt)
    fs = hs[0] if len(hs) else 10**9; ft = ht[0] if len(ht) else 10**9
    if fs == ft == 10**9: r = side * (c[j1 - 1] - entry) / risk
    elif fs <= ft: r = -1.0
    else: r = Q.TR
    return r - Q.RT * entry / risk
def setups(o, h, l, c):
    sh, sl = LB.swings(h, l); n = len(c); out = []; used = set()
    for t in range(2, n - 1):
        for side, lvl in ((1, sh[t - 1]), (-1, sl[t - 1])):
            if not np.isfinite(lvl) or (side, lvl) in used: continue
            if side > 0 and not (c[t] > lvl and c[t - 1] <= lvl): continue
            if side < 0 and not (c[t] < lvl and c[t - 1] >= lvl): continue
            k = next((j for j in range(t - 1, max(t - 21, 0), -1) if (c[j] < o[j] if side > 0 else c[j] > o[j])), None)
            used.add((side, lvl))                     # each swing level can be broken only once
            if k is None: continue
            out.append((t, side, h[k], l[k]))
    return out
def exit_bar(h, l, c, i, side, entry, stop):
    risk = (entry - stop) * side; tgt = entry + side * Q.TR * risk; j1 = min(i + Q.MAXB, len(c))
    for j in range(i, j1):
        if (side > 0 and (l[j] <= stop or h[j] >= tgt)) or (side < 0 and (h[j] >= stop or l[j] <= tgt)): return j
    return j1 - 1
def run(tf, mode, rg):
    rows = []
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, tf)
        if d is None or len(d) < 400: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        cands = []
        for t, side, zh, zl in setups(o, h, l, c):
            stop = zl if side > 0 else zh
            if mode == "form":
                i = t + 1
                if i >= len(o): continue
                cands.append((i, side, o[i], stop, "market"))
            else:
                edge = zh if side > 0 else zl
                i = next((j for j in range(t + 1, min(t + 101, len(c) - 1)) if (l[j] <= edge if side > 0 else h[j] >= edge)), None)
                if i is None: continue
                cands.append((i, side, min(edge, o[i]) if side > 0 else max(edge, o[i]), stop, "limit"))
        busy = -1
        for i, side, e, stop, kind in sorted(cands, key=lambda x: x[0]):   # FIX: time order before one-trade-per-coin
            if i <= busy or not np.isfinite(e): continue
            r = Q.resolve(o, h, l, c, i, side, stop) if kind == "market" else limit_resolve(o, h, l, c, i, side, e, stop)
            if r is None: continue
            busy = exit_bar(h, l, c, i, side, e, stop)
            pct = abs(stop - e) / e; ctl = []
            for s in rg.integers(60, len(c) - Q.MAXB - 1, 20):
                cr = Q.resolve(o, h, l, c, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr)
            rows.append((d.index[min(i, len(d) - 1)], side, r, np.mean(ctl), pct))
    df = pd.DataFrame(rows, columns=["ts", "side", "r", "ctrl", "pct"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > 2.5 and h1 > 0 and h2 > 0
    lab = {"form": "on formation", "revisit": "first revisit"}[mode]
    print(f"  {tf:>2}h {lab:<14}{len(df):6d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R"
          f"  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  stop {df.pct.median()*100:.1f}%  {'PASS' if ok else 'REJECT'}")
if __name__ == "__main__":
    rg = np.random.default_rng(20261204)
    print("\n  ICT order blocks -- top 30, 2023-26\n")
    for tf in (1, 4, 12):
        for mode in ("form", "revisit"): run(tf, mode, rg)
