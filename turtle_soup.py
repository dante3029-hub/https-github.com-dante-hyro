#!/usr/bin/env python3
"""turtle_soup.py -- Turtle soup (Raschke), fixed before running (4 Dec 2026).
  long   bar t's low < the prior 20-bar low (bars t-20..t-1), that prior low set >= 4 bars before t, and bar t CLOSES
         back above it -> buy next open, stop = bar t's low.  Short = mirror on the 20-bar high.
  bars   1D, 12h, 4h (from 1h, UTC-aligned); top 30; 2023-26
  exits  "2R" and "trail" (setup_lab.py), min stop 0.5 ATR. 6 cells -> t > 2.5, halves > 0, avg > 0. Null first."""
import sys, numpy as np
import event_audit as EA, short_risk as SR, fvg_revisit as FV, setup_lab as S
def cands(o, h, l, c):
    n = len(c); out = []
    for t in range(21, n - 1):
        w = l[t - 20:t]; k = int(np.argmin(w)); pl = w[k]
        if l[t] < pl and (19 - k) >= 3 and c[t] > pl: out.append((t + 1, 1, l[t])); continue
        w = h[t - 20:t]; k = int(np.argmax(w)); ph = w[k]
        if h[t] > ph and (19 - k) >= 3 and c[t] < ph: out.append((t + 1, -1, h[t]))
    return out
if __name__ == "__main__":
    coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30); TFS = (24, 12, 4)
    sets = {}
    for tf in TFS:
        b = {c: EA.load_bars(c, tf) for c in coins}; sets[tf] = {k: v for k, v in b.items() if v is not None and len(v) > 300}
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL (must show |t| < 2)\n")
        for tf in TFS:
            for ex in ("2R", "trail"):
                df, t, *_ = S.evaluate(S.fake_world(sets[tf], 200 + tf), cands, ex, np.random.default_rng(tf), n_ctrl=10, min_stop_atr=0.5)
                print(f"  {tf:>2}h {ex:<6} {len(df):6d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261214)
    print("\n  Turtle soup -- top 30, 2023-26\n")
    for tf in TFS:
        for ex in ("2R", "trail"):
            print(S.line(f"{'1D' if tf == 24 else str(tf) + 'h'}  exit {ex}", *S.evaluate(sets[tf], cands, ex, rg, min_stop_atr=0.5), tmin=2.5))
