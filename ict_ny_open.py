#!/usr/bin/env python3
"""ict_ny_open.py -- ICT midnight New York open in the NY AM window (4 Dec 2026). Fixed before running. 1h, 2023-26.
  open     the open of the 1h bar starting 00:00 America/New_York (daylight saving handled)
  bias     daily Supertrend(10,3) + structure, previous daily (UTC) close (ict_htf_align.hourly_filter)
  long     bias +1; in the bars starting 08:00-10:00 New York time, once price has traded below the midnight open,
           the first bar that CLOSES back above it -> buy next open, stop = lowest low since midnight. Short = mirror.
           Once per day.
  exits    "2R", "trail" (setup_lab), min stop 0.5 ATR. 2 cells -> t > 2.2, both halves > 0, avg > 0. Null first."""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import event_audit as EA, short_risk as SR, fvg_revisit as FV, setup_lab as S, ict_smt_wide as W, ict_htf_align as A
def make_cands(d):
    ny = d.index.tz_localize("UTC").tz_convert("America/New_York"); hr = np.asarray(ny.hour); day = np.asarray(ny.normalize())
    F = A.hourly_filter(d)
    def cands(o, h, l, c):
        n = len(c); out = []
        for m in np.flatnonzero(hr == 0):
            mo = o[m]; lo, hi = np.inf, -np.inf; below = above = False
            for j in range(m, min(m + 12, n - 1)):
                if day[j] != day[m]: break
                lo, hi = min(lo, l[j]), max(hi, h[j])
                if hr[j] < 8: below |= l[j] < mo; above |= h[j] > mo; continue
                if hr[j] > 10: break
                below |= l[j] < mo; above |= h[j] > mo
                if F[j] == 1 and below and c[j] > mo: out.append((j + 1, 1, lo)); break
                if F[j] == -1 and above and c[j] < mo: out.append((j + 1, -1, hi)); break
        return out
    return cands
def run(bars, ex, rg, n_ctrl=20):
    frames = []
    for coin, d in bars.items():
        df, *_ = S.evaluate({coin: d}, make_cands(d), ex, rg, n_ctrl=n_ctrl, min_stop_atr=0.5)
        if len(df): frames.append(df.assign(coin=coin))
    return W.pool(frames)
if __name__ == "__main__":
    bars = {}
    for c in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(c, 1)
        if d is not None and len(d) > 1000: bars[c] = d[["open", "high", "low", "close"]]
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL (must show |t| < 2)\n")
        for ex in ("2R", "trail"):
            for w in range(2):
                df, t, *_ = run(S.fake_world(bars, 700 + w), ex, np.random.default_rng(w), n_ctrl=10)
                print(f"  {ex:<6} fake {w+1}: {len(df):5d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261219)
    print("\n  ICT midnight NY open, NY AM window, with daily bias -- top 30, 1h, 2023-26\n")
    for ex in ("2R", "trail"):
        print(S.line(f"exit {ex}", *run(bars, ex, rg), tmin=2.2))
