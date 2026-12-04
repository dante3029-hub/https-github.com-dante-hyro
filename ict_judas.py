#!/usr/bin/env python3
"""ict_judas.py -- ICT Judas swing (4 Dec 2026). Fixed before running. 1h bars, top 30, 2023-26.
  Asian range  high / low of the 00:00-05:59 UTC bars
  Judas        in 06:00-11:59 UTC: once price has traded above the Asian high, the first bar that CLOSES back below
               it -> short at the next open, stop = the highest high since 06:00. Mirror below the Asian low -> long.
               First trigger of the day only.
  exits        "2R" and "trail" (setup_lab.py), min stop 0.5 ATR; 2 cells -> t > 2.2, halves > 0, avg > 0. Null first."""
import sys, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, setup_lab as S
def make_cands(index):
    hour = index.hour.to_numpy(); day = index.normalize().to_numpy()
    def cands(o, h, l, c):
        n = len(c); out = []; t = 0
        while t < n - 1:
            if hour[t] != 0: t += 1; continue
            d0 = day[t]; asia = [j for j in range(t, min(t + 6, n)) if day[j] == d0 and hour[j] < 6]
            if len(asia) < 6: t += 1; continue
            AH, AL = h[asia].max(), l[asia].min(); hi_run, lo_run = -np.inf, np.inf; above = below = False
            for j in range(asia[-1] + 1, min(asia[-1] + 7, n - 1)):
                if day[j] != d0 or not (6 <= hour[j] < 12): break
                hi_run, lo_run = max(hi_run, h[j]), min(lo_run, l[j])
                above |= h[j] > AH; below |= l[j] < AL
                if above and c[j] < AH: out.append((j + 1, -1, hi_run)); break
                if below and c[j] > AL: out.append((j + 1, 1, lo_run)); break
            t += 24
        return out
    return cands
class Bars(dict): pass
def run_all(bars, ex, rg, n_ctrl=20):
    # cands depend on each coin's own timestamps
    rows = []
    import math
    frames = []
    for coin, d in bars.items():
        df, *_ = S.evaluate({coin: d}, make_cands(d.index), ex, rg, n_ctrl=n_ctrl, min_stop_atr=0.5) if len(d) else (None,)
        if df is not None and len(df): frames.append(df)
    df = pd.concat(frames).sort_values("ts")
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]
    return df, t, df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean(), m
if __name__ == "__main__":
    coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
    real = {c: EA.load_bars(c, 1) for c in coins}; real = {k: v for k, v in real.items() if v is not None and len(v) > 1000}
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL, 1h (must show |t| < 2)\n")
        for ex in ("2R", "trail"):
            for w in range(2):
                df, t, h1, h2, m = run_all(S.fake_world(real, 90 + w), ex, np.random.default_rng(w), n_ctrl=10)
                print(f"  {ex:<6} fake {w+1}: {len(df):6d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261212)
    print("\n  ICT Judas swing (Asian range, London window) -- 1h, top 30, 2023-26\n")
    for ex in ("2R", "trail"):
        df, t, h1, h2, m = run_all(real, ex, rg)
        print(S.line(f"1h  exit {ex}", df, t, h1, h2, m, tmin=2.2))
        for s, nm in ((1, "fake drop -> long"), (-1, "fake pop -> short")):
            x = df[df.side == s]; print(f"        {nm:<20}{len(x):6d}  avg {x.r.mean():+.3f}R  random {x.ctrl.mean():+.3f}R")
