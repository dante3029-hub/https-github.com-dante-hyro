#!/usr/bin/env python3
"""mom_robust.py -- is crypto momentum stable across neighbouring lookbacks? Fixed before running (5 Dec 2026).
  book     the book's momentum sleeve: rank coins by the past L-day log return (to the close of t-1), long the top 6,
           short the bottom 6, equal weight, hold 7 days, 7 staggered sub-books, 0.085%/side, funding daily
  lookbacks L = 7, 14, 21 (the book's), 28 days -- only L changes
  control  random scores, 40 seeds, same engine
  verdict  >= 3 of 4 lookbacks with positive excess in BOTH periods, and the pooled monthly t of the 21-day
           version across 2020-23 + 2023-26 > 2.5 (pooled from the mean / sd / n printed by each run)
  python3 mom_robust.py          2023-26 here (oos_book panels, 63 coins)
  python3 mom_robust.py --hist   Binance 2020-23 on the server (hist_test.py beside it)"""
import sys, zlib, math, numpy as np, pandas as pd
SEEDS, LBS = 40, (7, 14, 21, 28)
def main():
    if "--hist" in sys.argv:
        import hist_test as HT
        px, fn = HT.download(); P = HT.panels(px, fn); split = HT.SPLIT
        run = lambda sig: HT.run_sleeve(sig, P["PX"], P["R"], P["FN"], 6, 7, 7); W0 = HT.WARMUP; label = "Binance 2020-23"
    else:
        import oos_book as OB
        P = OB.build_panels(); split = None
        run = lambda sig: OB.run_sleeve(sig, P["PX"], P["R"], P["FN"], 6, 7, 7, None); W0 = OB.WARMUP; label = "63 coins 2023-26"
    PX, dates = P["PX"], P["dates"]; T, C = PX.shape; lp = np.log(PX)
    d = dates[W0:]; sp = split if split is not None else d[len(d) // 2]
    shp = lambda x: x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0.0
    ctrl = np.mean([run(lambda t, g=np.random.default_rng(zlib.crc32(f"mr{s}".encode())): g.random(C)) for s in range(SEEDS)], axis=0)[W0:]
    print(f"\n  Momentum lookback stability -- {label}: {C} coins, {d[0].date()} -> {d[-1].date()}\n")
    for L in LBS:
        sig = lambda t, L=L: lp[t - 1] - lp[t - 1 - L] if t >= L + 2 else np.full(C, np.nan)
        real = run(sig)[W0:]; exc = real - ctrl
        m = pd.Series(exc, index=d).resample("ME").sum(); m = m[m != 0]; t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
        h1, h2 = shp(exc[d < sp]), shp(exc[d >= sp])
        print(f"  {L:>2}-day  Sharpe {shp(real):5.2f}  excess {shp(exc):5.2f}  halves {h1:+.2f} / {h2:+.2f}  monthly t {t:+.2f} ({int((m>0).sum())}/{len(m)})"
              f"   [monthly excess mean {m.mean():.6f} sd {m.std(ddof=1):.6f} n {len(m)}]")
if __name__ == "__main__":
    main()
