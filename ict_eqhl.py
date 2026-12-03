#!/usr/bin/env python3
"""ict_eqhl.py -- ICT equal highs / equal lows liquidity sweep. Fixed before running (3 Dec 2026).
  bars     1h, top 30 coins, 2023-26
  swings   3 bars each side; a swing is usable only once confirmed (3 bars later)
  pool     two consecutive confirmed swing highs within 0.1 x ATR14 of each other, >= 5 bars apart,
           every high between them below the higher one; live for 200 bars or until price trades above it
  trigger  first bar that trades above the pool: if it CLOSES back below the higher swing -> short next open
           (mirror for equal lows -> long). The pool dies on that first touch either way.
  trade    stop = trigger bar's high (low); target 2R; max 48 bars then exit at the close;
           stop wins if both hit in one bar; 0.17% round trip charged in R
  control  20 random bars per trade: same coin, same side, same stop distance (%), same rules
  verdict  excess over control > 0 in both halves, monthly t > 2"""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV
K, TOL, GAP, LIFE, TR, MAXB, RT = 3, 0.1, 5, 200, 2.0, 48, 0.0017
def resolve(o, h, l, c, i, side, stop):
    e = o[i]; risk = (stop - e) * -side
    if not (np.isfinite(e) and risk > 0): return None
    tgt = e + side * TR * risk; j1 = min(i + MAXB, len(c))
    hh, ll = h[i:j1], l[i:j1]
    hs = np.flatnonzero(ll <= stop) if side > 0 else np.flatnonzero(hh >= stop)
    ht = np.flatnonzero(hh >= tgt) if side > 0 else np.flatnonzero(ll <= tgt)
    fs = hs[0] if len(hs) else 10**9; ft = ht[0] if len(ht) else 10**9
    if fs == ft == 10**9: r = side * (c[j1 - 1] - e) / risk
    elif fs <= ft: r = -1.0
    else: r = TR
    return r - RT * e / risk
def setups(h, l, c, atr):
    n = len(c); out = []
    for side, x in ((-1, h), (1, -l)):                 # equal highs -> short; equal lows (as -low) -> long
        piv = [i for i in range(K, n - K) if x[i] == x[i - K:i + K + 1].max()]
        pools = []
        for a, b in zip(piv, piv[1:]):
            conf = b + K
            if conf >= n or b - a < GAP or not np.isfinite(atr[conf]): continue
            top, bot = max(x[a], x[b]), min(x[a], x[b])
            if top - bot > TOL * atr[conf] or x[a + 1:b].max() >= top: continue
            pools.append((conf, top, bot))
        for conf, top, bot in pools:
            for t in range(conf + 1, min(conf + LIFE, n - 1)):
                if x[t] > top:
                    cl = c[t] if side < 0 else -c[t]
                    if cl < top: out.append((t + 1, side, h[t] if side < 0 else l[t]))
                    break
    return out
def main():
    rows = []; rg = np.random.default_rng(20261203)
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, 1)
        if d is None or len(d) < 1000: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        pc = np.r_[np.nan, c[:-1]]; atr = pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).ewm(alpha=1/14, adjust=False).mean().to_numpy()
        for i, side, stop in setups(h, l, c, atr):
            if i >= len(c) - 1: continue
            r = resolve(o, h, l, c, i, side, stop)
            if r is None: continue
            pct = abs(stop - o[i]) / o[i]; ctl = []
            for s in rg.integers(100, len(c) - MAXB - 1, 20):
                cr = resolve(o, h, l, c, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr)
            rows.append((d.index[i], coin, side, r, np.mean(ctl)))
    df = pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    print(f"\n  ICT equal highs/lows sweep, 1h, top 30, {df.ts.iloc[0].date()} -> {df.ts.iloc[-1].date()}\n")
    for s, lab in ((-1, "equal highs -> short"), (1, "equal lows -> long")):
        x = df[df.side == s]; print(f"  {lab:<21} {len(x):5d} trades  win {(x.r>0).mean()*100:3.0f}%  avg {x.r.mean():+.3f}R  random {x.ctrl.mean():+.3f}R")
    print(f"  both: {len(df)} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R"
          f"  monthly t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}")
    print("  by year: " + "  ".join(f"{y}: {g.r.mean():+.3f}R vs {g.ctrl.mean():+.3f}R ({len(g)})" for y, g in df.groupby(df.ts.dt.year)))
    print(f"  VERDICT: {'PASS' if t > 2 and h1 > 0 and h2 > 0 else 'REJECT'}")
if __name__ == "__main__":
    main()
