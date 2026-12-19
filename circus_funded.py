#!/usr/bin/env python3
"""
circus_funded.py -- how much does a FUNDED Circus account pay out, and can the funded rules be gamed? (11 Dec 2026)

One year of funded trading on real 1h prices (one coin per account, random start 2023-2026), fees 0.05% per side.
Payout every 14 days if the trader traded on >= 5 days in the cycle and the best day <= 40% of the cycle's profit;
the trader gets 80% of the withdrawn profit, the balance goes back to the start. Account closes at the max loss.

STYLES   random / trend / meanrev / breakout (from circus_grid.py), plus two that try to game the funded rules:
  lottery   1% risk, stop 1 ATR, target 6 ATR, hold up to 3 days: maximum swing allowed by the rules, so good
            cycles get paid and bad cycles only eat the buffer
  sniper    the lottery trader who also stops trading for the rest of the cycle once it is up >= 2% with
            5 trading days and the 40% rule satisfied, so a good cycle can't be given back
RULE SETS
  base      6% static max loss, rules above
  cushion   only profit above +2% can be withdrawn (a 2% cushion stays in the account), payout capped at 5%
  trailing  max loss trails 6% below the end-of-day high, stops trailing at the starting balance
  firstpay  base, but the first payout needs +4% and payouts start after 30 days; 50% split on the first payout
OUTPUT   per rule set and style: average total paid out per funded account in a year (% of account size), share of
         accounts ever paid, average life in days.
USAGE  python3 circus_funded.py [accounts per cell, default 3000]
"""
import sys
import numpy as np, pandas as pd
from numba import njit
import circus_grid as G

FEE = G.FEE
YEAR_H = 365 * 24


def build_lottery(P, rg):
    out = []; n = len(P["c"]); i = 200
    while i < n - 80:
        side = 1 if rg.random() < 0.5 else -1
        e = P["o"][i]; sd = max(P["atr"][i - 1] / e, 0.002)
        j, ret, mae = G.walk(P, i, side, sd, 6 * sd, 72)
        out.append((i, j, side, sd, ret, mae))
        i = j + 1 + int(rg.integers(2, 12))
    return out


@njit(cache=True)
def funded(tr, start_i, maxloss, cushion, cap, trailing, first_min, first_wait_d, first_split, sniper,
           cycle_days, min_days, min_profit, cushion_first_only, risk, consist, lev):
    """returns (total paid to trader as a fraction of the account, days alive, number of payouts)."""
    n = tr.shape[0]
    k = np.searchsorted(tr[:, 0], start_i)
    end = start_i + YEAR_H
    eq = 1.0; floor = 1.0 - maxloss; hwm = 1.0
    cycle = 0; cyc_len = cycle_days * 24
    daypnl = np.zeros(cycle_days + 1); traded = np.zeros(cycle_days + 1)
    paid = 0.0; npay = 0; alive_until = end; cur_day = -1; sitting = False
    while k < n and tr[k, 1] < end:
        i = int(tr[k, 0]); j = int(tr[k, 1])
        c = (i - start_i) // cyc_len
        if c != cycle:
            # payout check for the finished cycle(s)
            profit = eq - 1.0
            cu = cushion if (npay == 0 or not cushion_first_only) else 0.0
            withdraw = profit - cu
            total = daypnl.sum()
            ok = (traded.sum() >= min_days) and (withdraw > 0) and (profit >= min_profit) and (total > 0) and ((not consist) or daypnl.max() <= 0.4 * total)
            if npay == 0 and (cycle + 1) * cycle_days < first_wait_d:
                ok = False
            if npay == 0 and profit < first_min:
                ok = False
            if ok:
                w = min(withdraw, cap)
                split = first_split if npay == 0 else 0.8
                paid += split * w; npay += 1
                eq -= w; hwm = eq
            cycle = c; daypnl[:] = 0.0; traded[:] = 0.0; sitting = False
        d = ((i - start_i) % cyc_len) // 24
        day_abs = (i - start_i) // 24
        if day_abs != cur_day:
            cur_day = day_abs
            if trailing:
                hwm = max(hwm, eq)
                floor = min(1.0, max(floor, hwm - maxloss))
        if sitting:
            k += 1; continue
        sd = tr[k, 3]; ret = tr[k, 4]; mae = tr[k, 5]
        notional = min(risk * eq / sd, lev * eq)
        worst = eq - notional * (mae + FEE)
        if worst <= floor:
            alive_until = i; break
        pnl = notional * (ret - 2 * FEE)
        eq += pnl; daypnl[d] += pnl; traded[d] = 1.0
        if sniper:
            total = daypnl.sum()
            cu = cushion if (npay == 0 or not cushion_first_only) else 0.0
            if eq - 1.0 - cu >= max(0.02, min_profit) and traded.sum() >= min_days and total > 0 and ((not consist) or daypnl.max() <= 0.4 * total):
                sitting = True
        k += 1
    return paid, (alive_until - start_i) / 24.0, npay


B = dict(maxloss=0.06, cushion=0.0, cap=1.0, trailing=False, first_min=0.0, first_wait_d=0, first_split=0.8,
         cycle_days=14, min_days=5, min_profit=0.0, cushion_first_only=False, risk=0.01, consist=True, lev=3.0)
RULES2 = {
    "base (14d)":                 dict(B),
    "30-day payouts":             dict(B, cycle_days=30),
    "30d + 8 trading days":       dict(B, cycle_days=30, min_days=8),
    "min 1% profit to withdraw":  dict(B, min_profit=0.01),
    "cushion first payout only":  dict(B, cushion=0.02, cushion_first_only=True),
    "30d + cushion first only":   dict(B, cycle_days=30, cushion=0.02, cushion_first_only=True),
    "30d + 8 days + 1% min":      dict(B, cycle_days=30, min_days=8, min_profit=0.01),
    "full cushion (old)":         dict(B, cushion=0.02, cap=0.05),
}
RULES = {
    "base":     dict(maxloss=0.06, cushion=0.0,  cap=1.0,  trailing=False, first_min=0.0,  first_wait_d=0,  first_split=0.8),
    "cushion":  dict(maxloss=0.06, cushion=0.02, cap=0.05, trailing=False, first_min=0.0,  first_wait_d=0,  first_split=0.8),
    "trailing": dict(maxloss=0.06, cushion=0.0,  cap=1.0,  trailing=True,  first_min=0.0,  first_wait_d=0,  first_split=0.8),
    "firstpay": dict(maxloss=0.06, cushion=0.0,  cap=1.0,  trailing=False, first_min=0.04, first_wait_d=30, first_split=0.5),
}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rg = np.random.default_rng(13)
    data = G.load()
    styles = ["random", "trend", "meanrev", "breakout"]
    trades = {s: {c: np.array(G.build_trades(P, s, rg), float).reshape(-1, 6) for c, P in data.items()} for s in styles}
    trades["lottery"] = {c: np.array(build_lottery(P, rg), float).reshape(-1, 6) for c, P in data.items()}
    trades["sniper"] = trades["lottery"]
    coins = list(data)
    starts = [(c, int(rg.integers(300, len(data[c]["c"]) - YEAR_H - 10))) for c in (coins[x] for x in rg.integers(len(coins), size=n))]
    rows = []
    for rn, R in RULES2.items():
        print(f"\n{rn}: " + ", ".join(f"{k}={v}" for k, v in R.items()))
        for s in styles + ["lottery", "sniper"]:
            res = np.array([funded(trades[s][c], i, R["maxloss"], R["cushion"], R["cap"], R["trailing"], R["first_min"],
                                   R["first_wait_d"], R["first_split"], s == "sniper",
                                   R["cycle_days"], R["min_days"], R["min_profit"], R["cushion_first_only"],
                                   R["risk"], R["consist"], R["lev"]) for c, i in starts])
            paid, life, npay = res[:, 0], res[:, 1], res[:, 2]
            rows.append(dict(rules=rn, style=s, avg_paid=paid.mean(), median_paid=np.median(paid),
                             ever_paid=(npay > 0).mean(), life_days=life.mean()))
            print(f"  {s:<9} paid per account {paid.mean()*100:5.2f}% of size  (median {np.median(paid)*100:4.2f}%)"
                  f"  ever paid {(npay>0).mean()*100:4.1f}%  avg life {life.mean():5.0f} days", flush=True)
    pd.DataFrame(rows).to_csv("circus_funded.csv", index=False)


if __name__ == "__main__":
    main()
