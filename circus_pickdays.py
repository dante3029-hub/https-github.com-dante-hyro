#!/usr/bin/env python3
"""circus_pickdays.py -- Dante's idea (20 Dec 2026): NO max drawdown, trader picks the time limit.
Account just can't go below zero (floor = 0). No consistency, no risk cap, 3x leverage cap. Targets 5/10/20%,
days 7/14/30/60. Same styles and gambler as circus_lowpass.py. USAGE python3 circus_pickdays.py [attempts] [daily]  (daily = add a 2/3/5% daily loss limit, still no max loss)"""
import sys
import numpy as np
import circus_lowpass as L, circus_grid as G

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    rg = np.random.default_rng(21); data = G.load()
    styles = ["random", "trend", "meanrev", "breakout"]
    trades = {s: {c: np.array(G.build_trades(P, s, rg), float).reshape(-1, 6) for c, P in data.items()} for s in styles}
    coins = list(data)
    starts = [(c, int(rg.integers(300, len(data[c]["c"]) - 24 * 70))) for c in (coins[x] for x in rg.integers(len(coins), size=n))]
    dls = [None] if "daily" not in sys.argv else [0.02, 0.03, 0.05]
    for dl in dls:
      for tgt in (0.05, 0.10, 0.20):
        for days in ((7, 14, 30, 60) if dl is None else (7, 14, 30)):
            R = dict(target=tgt, days=days, maxloss=1.0, daily=dl)
            nm = np.mean([np.mean([L.run_normal(trades[s][c], i, R, 0.01) for c, i in starts]) for s in styles])
            gm = np.mean([L.run_gambler(data[c], i, R, rg) for c, i in starts])
            print(f"  daily {dl}  +{tgt*100:2.0f}% in {days:2d} days   normal {nm*100:5.1f}%   gambler {gm*100:5.1f}%", flush=True)

if __name__ == "__main__":
    main()
