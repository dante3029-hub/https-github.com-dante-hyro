#!/usr/bin/env python3
"""liq_price.py -- 'liquidation rebound', price-only version (5 Dec 2026). Fixed before running.
  event    the equal-weight basket of the 20 most-traded coins fell more than 10% over the 3 days to the close of t-1
  trade    long the basket over days t..t+4 (5 daily returns), 0.17% round trip; no new event while in a trade
  control  every non-event day in the same sample, same 5-day hold (mean), and 2,000 random draws of the same count
  verdict  pooled with the other period: >= 30 events, average > random in BOTH periods, and still > random
           without the single best event
  python3 liq_price.py (63 coins, 2023-26)  |  python3 liq_price.py --hist (Binance 2020-23, server)"""
import sys, numpy as np, pandas as pd
def run(R, QV, dates, label):
    liq = np.nanmedian(QV, axis=0); top = np.argsort(np.nan_to_num(liq, nan=-1))[-20:]
    b = np.nanmean(np.where(np.isfinite(R[:, top]), R[:, top], np.nan), axis=1); b = np.nan_to_num(b)
    b3 = pd.Series(1 + b).rolling(3).apply(np.prod, raw=True).to_numpy() - 1
    f5 = np.array([np.prod(1 + b[t:t + 5]) - 1 if t + 5 <= len(b) else np.nan for t in range(len(b))]) - 0.0017
    ev, busy = [], -1
    for t in range(4, len(b) - 5):
        if t > busy and b3[t - 1] < -0.10: ev.append(t); busy = t + 4
    r = f5[ev]; base = np.nanmean(f5[45:]); rg = np.random.default_rng(1)
    pool = np.flatnonzero(np.isfinite(f5[45:])) + 45
    draws = np.array([np.nanmean(f5[rg.choice(pool, len(ev))]) for _ in range(2000)])
    p = (draws >= r.mean()).mean()
    print(f"\n  Liquidation rebound, price only -- {label}: {dates[0].date()} -> {dates[-1].date()}\n")
    print(f"  {len(ev)} events  avg 5-day {r.mean()*100:+.2f}%  every day {base*100:+.2f}%  win {np.mean(r>0)*100:.0f}%  worst {r.min()*100:+.1f}%"
          f"  without best {np.sort(r)[:-1].mean()*100:+.2f}%  random-draw p {p:.3f}")
    print("  events: " + ", ".join(f"{dates[e].date()} {x*100:+.1f}%" for e, x in zip(ev, r)))
if __name__ == "__main__":
    if "--hist" in sys.argv:
        import hist_test as HT
        px, fn = HT.download(); P = HT.panels(px, fn); run(P["R"], P["QV"], P["dates"], "Binance 2020-23")
    else:
        import oos_book as OB, warnings; warnings.filterwarnings("ignore")
        P = OB.build_panels(); run(P["R"], P["QV"], P["dates"], "63 coins 2023-26")
