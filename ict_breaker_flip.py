#!/usr/bin/env python3
"""ict_breaker_flip.py -- breaker blocks traded THROUGH the zone (Dante, 4 Dec 2026). Fixed before running.
  setup    exactly ict_breaker.py: OB (ict_ob, fixed) -> close through its far side within 100 bars ->
           first bar within 100 bars that reaches the zone edge again
  trade    instead of fading it, trade through it: broken bullish OB -> LONG when price comes back up to the
           OB low (stop-order fill at the edge, or the bar's open if it gaps past); stop = same distance as the
           original trade, on the other side; 2R; 48 bars; fill bar hitting the stop = loss
  FIX 4 Dec: first run filled at the touch and counted that bar's earlier low as a stop-out (wrong intrabar
           order: 0/44 months). Entry is now the NEXT bar's open, market order.
  one trade per coin; control 20 random bars same side/stop %; 0.17% round trip; 3 cells -> t > 2.2, halves > 0  FIX 4 Dec (2): candidate trades sorted by ENTRY bar before the one-trade-per-coin rule (selection leak).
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
            edge = zl if ob_side > 0 else zh; fade_stop = zh if ob_side > 0 else zl
            i = next((j for j in range(b + 1, min(b + 101, n - 1)) if (h[j] >= edge if ob_side > 0 else l[j] <= edge)), None)
            if i is None or i + 1 >= n - 1 or not np.isfinite(o[i + 1]): continue
            e = o[i + 1]; cands.append((i + 1, ob_side, e, e - ob_side * abs(fade_stop - edge), abs(fade_stop - edge)))
        for i, side, e, stop, risk in sorted(cands, key=lambda x: x[0]):   # FIX: time order before one-trade-per-coin
            if i <= busy: continue
            r = Q.resolve(o, h, l, c, i, side, stop)
            if r is None: continue
            busy = OB.exit_bar(h, l, c, i, side, e, stop)
            pct = risk / e; ctl = []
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
if __name__ == "__main__":
    rg = np.random.default_rng(20261206)
    print("\n  Breaker blocks traded through the zone -- top 30, 2023-26\n")
    for tf in (1, 4, 12): run(tf, rg)
