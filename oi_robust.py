#!/usr/bin/env python3
"""oi_robust.py -- OI rank stability across lookbacks (5 Dec 2026). Fixed before running.
  book     exactly the OI rank sleeve as backtested (oos_book.run_sleeve, n=5, hold 3, 3 phases, STOP_PLATEAU,
           coins with OI), scores = mean percentile rank of OI change over the lookbacks
  cells    lookbacks (3,), (7,), (14,) alone, and the book's blend (3,5,7,10,14)
  control  random scores, 40 seeds, same engine
  periods  PRE (2023 -> Feb 2024, never used to build it) and FIT (Feb 2024 -> Aug 2026), as in published.py
  verdict  all 4 positive excess in both periods; pooled monthly t of the blend > 2"""
import zlib, math, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
import oos_book as OB, published as PB
oi_scores = OB.oi_scores
P = OB.build_panels(); PX, R, FN, OI, dates = P["PX"], P["R"], P["FN"], P["OI"], P["dates"]; C = PX.shape[1]
cols = np.asarray(P["has_oi"], bool); per = PB.periods(dates)
run = lambda sig: OB.run_sleeve(sig, PX, R, FN, 5, 3, 3, OB.STOP_PLATEAU, cols)
ctrl = np.mean([run(OB.sig_random(C, zlib.crc32(f"oir{s}".encode()))) for s in range(40)], axis=0)
print(f"\n  OI rank lookback stability -- {int(cols.sum())} coins with OI, {dates[OB.WARMUP].date()} -> {dates[-1].date()}\n")
for lbs in ((3,), (7,), (14,), (3, 5, 7, 10, 14)):
    real = run(lambda t, lbs=lbs: oi_scores(OI, t - 1, lookbacks=lbs)); exc = real - ctrl
    pre, fit, al = (PB.sharpe(exc[per[k]]) for k in ("PRE", "FIT", "ALL")); t, up, nm = PB.mt(dates[per["ALL"]], exc[per["ALL"]])
    print(f"  lookbacks {str(lbs):<18} Sharpe {PB.sharpe(real[per['ALL']]):5.2f}  excess PRE {pre:+.2f}  FIT {fit:+.2f}  ALL {al:+.2f}  monthly t {t:+.2f} ({up}/{nm})")
