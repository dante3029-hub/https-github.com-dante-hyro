#!/usr/bin/env python3
"""ict_eqhl_tf.py -- equal highs/lows on 4h and 12h (Dante, 4 Dec 2026). Fixed before running.
  Same pools, triggers, stops, 2R target and 48-BAR max as ict_eqhl.py / ict_eqhl_flip.py; only the bar size changes.
  modes    reversal (sweep then fade), flip (trade with the sweep), break (close beyond, trade with it)
  6 cells -> pass needs monthly t > 2.5 and both halves > 0"""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, ict_eqhl as Q, ict_eqhl_flip as F
def run(tf, mode):
    rows = []; rg = np.random.default_rng(1000 * tf + len(mode))
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, tf)
        if d is None or len(d) < 400: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        pc = np.r_[np.nan, c[:-1]]; atr = pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).ewm(alpha=1/14, adjust=False).mean().to_numpy()
        sets = Q.setups(h, l, c, atr) if mode == "reversal" else F.setups(h, l, c, atr, mode)
        for i, side, stop in sets:
            if i >= len(c) - 1: continue
            r = Q.resolve(o, h, l, c, i, side, stop)
            if r is None: continue
            pct = abs(stop - o[i]) / o[i]; ctl = []
            for s in rg.integers(60, len(c) - Q.MAXB - 1, 20):
                cr = Q.resolve(o, h, l, c, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr)
            rows.append((d.index[i], side, r, np.mean(ctl), pct))
    df = pd.DataFrame(rows, columns=["ts", "side", "r", "ctrl", "pct"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > 2.5 and h1 > 0 and h2 > 0
    print(f"  {tf:>2}h {mode:<9} {len(df):5d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R"
          f"  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  stop {df.pct.median()*100:.1f}%  {'PASS' if ok else 'REJECT'}")
if __name__ == "__main__":
    print("\n  Equal highs/lows on higher timeframes -- top 30, 2023-26\n")
    for tf in (4, 12):
        for mode in ("reversal", "flip", "break"): run(tf, mode)
