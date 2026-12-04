#!/usr/bin/env python3
"""ict_po3.py -- ICT Power of 3 / AMD, daily and weekly (4 Dec 2026). Fixed before running.
  DAILY  (1h bars) open O = the 00:00 UTC bar's open. In 00:00-07:59: once the low has gone >= 1 x ATR14(1h) below O
         (manipulation), the first bar that CLOSES back above O -> long next open, stop = lowest low since 00:00.
         Mirror (high >= 1 ATR above O, close back below) -> short. First trigger per day.
  WEEKLY (4h bars) O = Monday 00:00 UTC open; window Monday + Tuesday; ATR14(4h); stop = the week's extreme so far.
  exits  "2R" and "trail" (setup_lab.py), min stop 0.5 ATR. 4 cells -> t > 2.4, both halves > 0, avg > 0. Null first."""
import sys, math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, setup_lab as S
def make_cands(index, weekly):
    if weekly:
        start = np.asarray((index.dayofweek == 0) & (index.hour == 0)); per = np.asarray(index.to_period("W").astype(str))
        inwin = np.asarray(index.dayofweek <= 1)
    else:
        start = np.asarray(index.hour == 0); per = np.asarray(index.normalize().astype(str)); inwin = np.asarray(index.hour < 8)
    def cands(o, h, l, c):
        A = S.atr14(h, l, c); n = len(c); out = []
        for t in np.flatnonzero(start):
            if t < 15 or not np.isfinite(A[t - 1]): continue
            O = o[t]; a = A[t - 1]; lo, hi = np.inf, -np.inf; dn = up = False
            for j in range(t, n - 1):
                if per[j] != per[t] or not inwin[j]: break
                lo, hi = min(lo, l[j]), max(hi, h[j])
                dn |= lo <= O - a; up |= hi >= O + a
                if dn and c[j] > O: out.append((j + 1, 1, lo)); break
                if up and c[j] < O: out.append((j + 1, -1, hi)); break
        return out
    return cands
def run_all(bars, weekly, ex, rg, n_ctrl=20):
    frames = []
    for coin, d in bars.items():
        df, *_ = S.evaluate({coin: d}, make_cands(d.index, weekly), ex, rg, n_ctrl=n_ctrl, min_stop_atr=0.5)
        if len(df): frames.append(df)
    df = pd.concat(frames).sort_values("ts")
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]
    return df, t, df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean(), m
if __name__ == "__main__":
    coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
    sets = {}
    for weekly, tf in ((False, 1), (True, 4)):
        b = {c: EA.load_bars(c, tf) for c in coins}; sets[weekly] = {k: v for k, v in b.items() if v is not None and len(v) > 400}
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL (must show |t| < 2)\n")
        for weekly in (False, True):
            for ex in ("2R", "trail"):
                df, t, *_ = run_all(S.fake_world(sets[weekly], 95 + weekly), weekly, ex, np.random.default_rng(1), n_ctrl=10)
                print(f"  {'weekly' if weekly else 'daily':<7}{ex:<6} {len(df):6d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261213)
    print("\n  ICT Power of 3 (AMD) -- top 30, 2023-26\n")
    for weekly in (False, True):
        for ex in ("2R", "trail"):
            df, t, h1, h2, m = run_all(sets[weekly], weekly, ex, rg)
            print(S.line(f"{'weekly 4h' if weekly else 'daily 1h'}  {ex}", df, t, h1, h2, m, tmin=2.4))
