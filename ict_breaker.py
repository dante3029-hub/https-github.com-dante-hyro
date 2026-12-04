#!/usr/bin/env python3
"""ict_breaker.py -- ICT breaker blocks (4 Dec 2026). Fixed before running.
  OB       exactly ict_ob.setups (fixed version: one break per swing level)
  breaker  within 100 bars of the BOS, a CLOSE through the OB's far side (bullish OB: close < OB low)
  trade    first bar after that whose high reaches the OB low (bullish OB broken -> SHORT), within 100 bars:
           short at the OB low (or the bar's open if it opens above it); stop = OB high; 2R; 48 bars max.
           Mirror for a broken bearish OB -> long. Limit fill counts a loss if the fill bar hits the stop.
  one trade per coin at a time; control as ict_ob (20 random bars, same side and stop %); 0.17% round trip
  1h / 4h / 12h -> 3 cells: pass needs monthly t > 2.2 and both halves > 0  FIX 4 Dec (2): candidate trades sorted by ENTRY bar before the one-trade-per-coin rule (selection leak).
"""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, ict_eqhl as Q, ict_ob as OB
def run(tf, rg):
    rows = []
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, tf)
        if d is None or len(d) < 400: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); n = len(c); busy = -1
        cands = []
        for t, ob_side, zh, zl in OB.setups(o, h, l, c):
            b = next((j for j in range(t + 1, min(t + 101, n - 1)) if (c[j] < zl if ob_side > 0 else c[j] > zh)), None)
            if b is None: continue
            side = -ob_side; edge = zl if ob_side > 0 else zh; stop = zh if ob_side > 0 else zl
            i = next((j for j in range(b + 1, min(b + 101, n - 1)) if (h[j] >= edge if side < 0 else l[j] <= edge)), None)
            if i is None: continue
            cands.append((i, side, max(edge, o[i]) if side < 0 else min(edge, o[i]), stop))
        for i, side, e, stop in sorted(cands, key=lambda x: x[0]):      # FIX: time order before one-trade-per-coin
            if i <= busy: continue
            r = OB.limit_resolve(o, h, l, c, i, side, e, stop)
            if r is None: continue
            busy = OB.exit_bar(h, l, c, i, side, e, stop)
            pct = abs(stop - e) / e; ctl = []
            for s in rg.integers(60, n - Q.MAXB - 1, 20):
                cr = Q.resolve(o, h, l, c, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr)
            rows.append((d.index[i], side, r, np.mean(ctl), pct))
    df = pd.DataFrame(rows, columns=["ts", "side", "r", "ctrl", "pct"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > 2.2 and h1 > 0 and h2 > 0
    print(f"  {tf:>2}h  {len(df):6d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R"
          f"  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  stop {df.pct.median()*100:.1f}%  {'PASS' if ok else 'REJECT'}")
    for s, nm in ((1, "long (broken bearish OB)"), (-1, "short (broken bullish OB)")):
        x = df[df.side == s]; print(f"        {nm:<27}{len(x):6d}  avg {x.r.mean():+.3f}R  random {x.ctrl.mean():+.3f}R")
if __name__ == "__main__":
    rg = np.random.default_rng(20261205)
    print("\n  ICT breaker blocks -- top 30, 2023-26\n")
    for tf in (1, 4, 12): run(tf, rg)
