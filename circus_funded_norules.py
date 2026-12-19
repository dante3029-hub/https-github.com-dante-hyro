#!/usr/bin/env python3
"""circus_funded_norules.py -- funded stage with Dante's rules (20 Dec 2026): NO consistency rule, NO risk cap.
Kept: 6% static max loss, payout every 14 days, >= 5 trading days, 80% split, balance resets after payout.
Normal styles still risk 1% a trade. Gamers (lottery 1 ATR stop / 6 ATR target; sniper = lottery that stops for the
cycle once up >= 2%) are run at 1%, 2% and 5% risk, with the platform leverage cap at 3x and 10x.
Baseline row = the old house rules (1% cap + consistency) so the two can be compared on the same accounts.
USAGE  python3 circus_funded_norules.py [accounts, default 20000]"""
import sys
import numpy as np, pandas as pd
import circus_funded as F, circus_grid as G

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    rg = np.random.default_rng(13)
    data = G.load()
    normal = ["random", "trend", "meanrev", "breakout"]
    trades = {s: {c: np.array(G.build_trades(P, s, rg), float).reshape(-1, 6) for c, P in data.items()} for s in normal}
    trades["lottery"] = {c: np.array(F.build_lottery(P, rg), float).reshape(-1, 6) for c, P in data.items()}
    coins = list(data)
    starts = [(c, int(rg.integers(300, len(data[c]["c"]) - F.YEAR_H - 10))) for c in (coins[x] for x in rg.integers(len(coins), size=n))]
    def run(s, R, sniper):
        tr = trades["lottery" if s in ("lottery", "sniper") else s]
        res = np.array([F.funded(tr[c], i, R["maxloss"], R["cushion"], R["cap"], R["trailing"], R["first_min"], R["first_wait_d"],
                                 R["first_split"], sniper, R["cycle_days"], R["min_days"], R["min_profit"], R["cushion_first_only"],
                                 R["risk"], R["consist"], R["lev"]) for c, i in starts])
        return res[:, 0].mean(), (res[:, 2] > 0).mean()
    rows = []
    for lev in (3.0, 10.0):
        for consist, label in ((True, "old house rules (1% cap + consistency)"), (False, "Dante: no consistency, no cap")):
            base = dict(F.B, consist=consist, lev=lev)
            nm = np.mean([run(s, dict(base, risk=0.01), False)[0] for s in normal])
            rows.append(dict(lev=lev, rules=label, style="normal (avg of 4)", risk=0.01, avg_paid=nm))
            for s in ("lottery", "sniper"):
                for r in ((0.01,) if consist else (0.01, 0.02, 0.05)):
                    p, ever = run(s, dict(base, risk=r), s == "sniper")
                    rows.append(dict(lev=lev, rules=label, style=s, risk=r, avg_paid=p, ever_paid=ever))
            for r in rows[-(1 + (2 if consist else 6)):]:
                print(f"  lev {lev:.0f}x  {r['rules']:<40} {r['style']:<18} risk {r['risk']*100:3.0f}%  paid/yr {r['avg_paid']*100:5.2f}% of size", flush=True)
    pd.DataFrame(rows).to_csv("circus_funded_norules.csv", index=False)

if __name__ == "__main__":
    main()
