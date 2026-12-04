#!/usr/bin/env python3
"""ict_ote.py -- ICT Optimal Trade Entry, 62-79% retracement (4 Dec 2026). Fixed before running.
  impulse  BOS up: close above the latest confirmed swing high (3-bar swings), each level broken once.
           Leg low L = the latest confirmed swing low at the BOS bar. Leg high H = highest high from the BOS bar on,
           as known at the previous bar.
  trigger  within 100 bars of the BOS, the first bar whose low reaches H - 0.62 x (H - L) (the 62% level);
           cancelled if price trades below L first
  entry    next bar's open (market); stop just below L (the 100% level); skip if the open is already below L
  exits    "2R" (2R, 48 bars) and "trail" (no target, no time limit, 3 x ATR trailing) -- setup_lab.py
  bars     1h / 4h / 12h, top 30, 2023-26; mirror for shorts
  verdict  6 cells: monthly t > 2.5, both halves > 0, average R > 0.  Random-walk null run first."""
import sys, numpy as np
import event_audit as EA, short_risk as SR, fvg_revisit as FV, level_bos as LB, setup_lab as S
def cands(o, h, l, c):
    sh, sl = LB.swings(h, l); n = len(c); out = []; used = set()
    for side, hi, lo, SH, SL in ((1, h, l, sh, sl), (-1, -l, -h, -sl, -sh)):
        cl = c if side > 0 else -c
        for t in range(2, n - 1):
            lvl = SH[t - 1]
            if not np.isfinite(lvl) or (lvl in used and side > 0) or ((-lvl) in used and side < 0): continue
            if not (cl[t] > lvl and cl[t - 1] <= lvl): continue
            used.add(lvl if side > 0 else -lvl)
            L = SL[t]
            if not np.isfinite(L) or L >= lvl: continue
            H = hi[t]
            for j in range(t + 1, min(t + 101, n - 1)):
                if lo[j] < L: break
                if lo[j] <= H - 0.62 * (H - L):
                    out.append((j + 1, side, L if side > 0 else -L)); break
                H = max(H, hi[j])
    return out
if __name__ == "__main__":
    coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
    if "--null" in sys.argv:
        real = {c: EA.load_bars(c, 1) for c in coins}; real = {k: v for k, v in real.items() if v is not None and len(v) > 1000}
        print("\n  RANDOM-WALK NULL, 1h (must show |t| < 2)\n")
        for ex in ("2R", "trail"):
            for w in range(2):
                df, t, h1, h2, m = S.evaluate(S.fake_world(real, 70 + w), cands, ex, np.random.default_rng(w), n_ctrl=10)
                print(f"  {ex:<6} fake {w+1}: {len(df):6d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261210)
    print("\n  ICT OTE 62-79% -- top 30, 2023-26\n")
    for tf in (1, 4, 12):
        bars = {c: EA.load_bars(c, tf) for c in coins}; bars = {k: v for k, v in bars.items() if v is not None and len(v) > 400}
        for ex in ("2R", "trail"):
            print(S.line(f"{tf:>2}h  exit {ex}", *S.evaluate(bars, cands, ex, rg), tmin=2.5))
