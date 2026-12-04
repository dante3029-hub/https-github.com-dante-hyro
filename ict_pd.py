#!/usr/bin/env python3
"""ict_pd.py -- ICT premium / discount (4 Dec 2026). Fixed before running.
  range     latest confirmed swing high SH and swing low SL (3-bar swings, level_bos.swings), as known at t-1
  structure bullish after a close above the latest confirmed swing high, bearish after a close below the low
  long      structure bullish at t-1 and bar t's low reaches the discount half (<= (SH+SL)/2) -> enter next open,
            stop = SL. Short = mirror (bearish, high reaches the premium half, stop = SH). One trade per range.
  min stop  trades with a stop closer than 0.5 x ATR14 are skipped (added after the null showed tiny ranges
            making fees -8R; before any real run)
  exits     "2R" and "trail" (setup_lab.py); 1h/4h/12h; 6 cells -> t > 2.5, halves > 0, avg > 0. Null first."""
import sys, numpy as np
import event_audit as EA, short_risk as SR, fvg_revisit as FV, level_bos as LB, setup_lab as S
def cands(o, h, l, c):
    sh, sl = LB.swings(h, l); n = len(c); st = np.full(n, np.nan); s = np.nan
    for t in range(1, n):
        if np.isfinite(sh[t - 1]) and c[t] > sh[t - 1]: s = 1.0
        elif np.isfinite(sl[t - 1]) and c[t] < sl[t - 1]: s = -1.0
        st[t] = s
    out = []; used = set()
    for t in range(2, n - 1):
        H, L = sh[t - 1], sl[t - 1]
        if not (np.isfinite(H) and np.isfinite(L) and H > L) or (H, L) in used: continue
        mid = (H + L) / 2
        if st[t - 1] == 1 and l[t] <= mid: out.append((t + 1, 1, L)); used.add((H, L))
        elif st[t - 1] == -1 and h[t] >= mid: out.append((t + 1, -1, H)); used.add((H, L))
    return out
if __name__ == "__main__":
    coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
    if "--null" in sys.argv:
        real = {c: EA.load_bars(c, 1) for c in coins}; real = {k: v for k, v in real.items() if v is not None and len(v) > 1000}
        print("\n  RANDOM-WALK NULL, 1h (must show |t| < 2)\n")
        for ex in ("2R", "trail"):
            for w in range(2):
                df, t, h1, h2, m = S.evaluate(S.fake_world(real, 80 + w), cands, ex, np.random.default_rng(w), n_ctrl=10, min_stop_atr=0.5)
                print(f"  {ex:<6} fake {w+1}: {len(df):6d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261211)
    print("\n  ICT premium / discount -- top 30, 2023-26\n")
    for tf in (1, 4, 12):
        bars = {c: EA.load_bars(c, tf) for c in coins}; bars = {k: v for k, v in bars.items() if v is not None and len(v) > 400}
        for ex in ("2R", "trail"):
            print(S.line(f"{tf:>2}h  exit {ex}", *S.evaluate(bars, cands, ex, rg, min_stop_atr=0.5), tmin=2.5))
