#!/usr/bin/env python3
"""ict_eqhl_flip.py -- Dante's flip of the equal highs/lows test (4 Dec 2026). Fixed before running.
  pools    exactly as ict_eqhl.py (confirmed 3-bar swings, within 0.1 ATR, >= 5 bars apart, 200-bar life)
  A FLIP   same trigger as ict_eqhl (wick through, close back inside) but trade WITH the sweep:
           equal highs -> long, stop at the trigger bar's low; equal lows -> short, stop at its high
  B BREAK  first bar through the pool CLOSES beyond it: equal highs -> long, stop at that bar's low;
           equal lows -> short, stop at its high
  trade    next open, 2R, 48 bars max, 0.17% round trip in R; control as ict_eqhl (20 random bars,
           same side and stop %).  Two cells: pass needs monthly t > 2.2 and both halves > 0."""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, ict_eqhl as Q
def setups(h, l, c, atr, mode):
    n = len(c); out = []
    for pool_side, x in ((1, h), (-1, -l)):            # +1 = equal highs, -1 = equal lows
        piv = [i for i in range(Q.K, n - Q.K) if x[i] == x[i - Q.K:i + Q.K + 1].max()]
        for a, b in zip(piv, piv[1:]):
            conf = b + Q.K
            if conf >= n or b - a < Q.GAP or not np.isfinite(atr[conf]): continue
            top, bot = max(x[a], x[b]), min(x[a], x[b])
            if top - bot > Q.TOL * atr[conf] or x[a + 1:b].max() >= top: continue
            for t in range(conf + 1, min(conf + Q.LIFE, n - 1)):
                if x[t] > top:
                    cl = c[t] if pool_side > 0 else -c[t]
                    back_inside = cl < top
                    if (mode == "flip" and back_inside) or (mode == "break" and not back_inside):
                        side = pool_side                   # with the move through the pool
                        out.append((t + 1, side, l[t] if side > 0 else h[t]))
                    break
    return out
def run(mode):
    rows = []; rg = np.random.default_rng(20261204)
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, 1)
        if d is None or len(d) < 1000: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        pc = np.r_[np.nan, c[:-1]]; atr = pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).ewm(alpha=1/14, adjust=False).mean().to_numpy()
        for i, side, stop in setups(h, l, c, atr, mode):
            if i >= len(c) - 1: continue
            r = Q.resolve(o, h, l, c, i, side, stop)
            if r is None: continue
            pct = abs(stop - o[i]) / o[i]; ctl = []
            for s in rg.integers(100, len(c) - Q.MAXB - 1, 20):
                cr = Q.resolve(o, h, l, c, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr)
            rows.append((d.index[i], coin, side, r, np.mean(ctl), pct))
    df = pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl", "pct"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    lab = {"flip": "A  FLIP (wick through, close back in, trade with the sweep)", "break": "B  BREAKOUT (close beyond the pool, trade with it)"}[mode]
    print(f"\n  {lab}")
    for s, nm in ((1, "equal highs -> long"), (-1, "equal lows -> short")):
        x = df[df.side == s]; print(f"    {nm:<20} {len(x):5d} trades  win {(x.r>0).mean()*100:3.0f}%  avg {x.r.mean():+.3f}R  random {x.ctrl.mean():+.3f}R")
    print(f"    both: {len(df)} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})"
          f"  halves {h1:+.3f} / {h2:+.3f}  median stop {df.pct.median()*100:.2f}%  VERDICT: {'PASS' if t > 2.2 and h1 > 0 and h2 > 0 else 'REJECT'}")
if __name__ == "__main__":
    print("\n  Equal highs/lows, flipped -- 1h, top 30, 2023-26")
    run("flip"); run("break")
