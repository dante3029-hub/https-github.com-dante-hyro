#!/usr/bin/env python3
"""
circus_fun.py -- test FUN challenge acts for Circus on real 1h prices (11 Dec 2026).
Reuses the trader styles and trade lists from circus_grid.py (random, trend, meanrev, breakout, supertrend)
and a rule-gaming gambler. House rules on most acts: max 1% risk per trade + consistency (best day <= 40% of profit),
because the grid search showed those two are what stop gamblers.

ACTS
  Wheel of Fortune   spin at the start: target 6/8/10/12/15%, time 14/21/30 days; 1% risk, consistency
  Escape Artist      start in a -5% hole (equity 95%), escape to 105%; blown at 90%; 30 days; 1% risk
  Trapeze            every trade must be the opposite side to the last one; +8%, 30 days; 1% risk, consistency
  Upside Down        shorts only; +8%, 30 days; 1% risk, consistency
  Fire Hour          you may only open trades 13:00-17:00 UTC (NY open); +8%, 30 days; 1% risk, consistency
  Clown Car          at least 15 trades, max 0.5% risk each; +6%, 30 days; 5% max loss
  Shrinking Rope     daily loss limit starts at 4% and shrinks 1% after every losing day (min 1%); +8%, 30 days
  Strongman          target starts at +6% and rises 2% every week you have not passed; 30 days; 1% risk, consistency
  Knife Thrower      +10% before -5%, at least 5 trades, max 1% risk, 30 days (skill version, for comparison)
USAGE  python3 circus_fun.py [attempts, default 3000]
"""
import sys
import numpy as np, pandas as pd
import circus_grid as G

FEE = G.FEE
F_NORULES = False  # set by circus_norules.py so it writes its own csv


def act_rules():
    return {
        "Wheel of Fortune": dict(wheel=True, risk=0.01, consist=True, maxloss=None),
        "Escape Artist":    dict(target=0.05, start_eq=0.95, maxloss=0.10, days=30, risk=0.01, consist=True),
        "Trapeze":          dict(target=0.08, days=30, risk=0.01, consist=True, alternate=True, maxloss=None),
        "Upside Down":      dict(target=0.08, days=30, risk=0.01, consist=True, side_only=-1, maxloss=None),
        "Fire Hour":        dict(target=0.08, days=30, risk=0.01, consist=True, hours=(13, 17), maxloss=None),
        "Clown Car":        dict(target=0.06, days=30, risk=0.005, consist=True, min_trades=15, maxloss=0.05),
        "Shrinking Rope":   dict(target=0.08, days=30, risk=0.01, consist=True, shrink=True, maxloss=None),
        "Strongman":        dict(target=0.06, days=30, risk=0.01, consist=True, strongman=True, maxloss=None),
        "Knife Thrower":    dict(target=0.10, days=30, risk=0.01, consist=True, min_trades=5, maxloss=0.05),
    }


def act_rules_easy():
    """set 2: aimed at 11-30% pass rates for normal traders, gamblers no better."""
    H = dict(risk=0.01, consist=True, maxloss=None)
    return {
        "Wheel of Fortune Lite": dict(H, wheel=(0.04, 0.05, 0.06, 0.07, 0.08), wheel_days=(30, 45, 60)),
        "Safety Net":         dict(H, target=0.06, days=45, maxloss=0.06, lives=2),
        "Hall of Mirrors":    dict(H, target=0.04, days=45, maxloss=0.08, mirror=2.0),
        "Popcorn":            dict(H, target=0.04, days=45, maxloss=0.06, min_wins=10),
        "Ferris Wheel":       dict(H, target=0.05, days=60, maxloss=0.06),
        "Strongman Lite":     dict(H, target=0.04, days=45, strongman=0.01),
        "Lion Tamer":         dict(H, target=0.06, days=45, daily=0.03, maxloss=0.06),
        "Cannonball Lite":    dict(H, target=0.05, days=21, maxloss=0.06),
        "Upside Down Lite":   dict(H, target=0.05, days=45, side_only=-1, maxloss=0.06),
    }


def spin(R, rg):
    R = dict(R)
    if R.get("wheel"):
        tv = R["wheel"] if isinstance(R["wheel"], tuple) else (0.06, 0.08, 0.10, 0.12, 0.15)
        dv = R.get("wheel_days", (14, 21, 30))
        R["target"] = float(rg.choice(tv)); R["days"] = int(rg.choice(dv))
    return R


def target_at(R, day):
    t = R["target"]
    if R.get("strongman"):
        t += (0.02 if R["strongman"] is True else R["strongman"]) * (day // 7)
    return t


def daily_limit(R, losing_days):
    if R.get("shrink"):
        return max(0.01, 0.04 - 0.01 * losing_days)
    return R.get("daily")


def run_normal(tr, hour0, start_i, R):
    hours = R["days"] * 24
    lo = np.searchsorted(tr[:, 0], start_i); hi = np.searchsorted(tr[:, 1], start_i + hours, side="right")
    start_eq = R.get("start_eq", 1.0)
    eq = start_eq; day_start_eq = eq; cur_day = -1; daypnl = {}; ntr = 0; last_side = 0; losing_days = 0
    lives = R.get("lives", 1); low = eq; wins = 0
    risk = 0.01 if R["risk"] is None else min(0.01, R["risk"])
    for k in range(lo, hi):
        i, j, side, sd, ret, mae = tr[k]
        if R.get("side_only") and side != R["side_only"]: continue
        if R.get("alternate") and side == last_side: continue
        if R.get("hours"):
            tod = (hour0 + int(i)) % 24
            if not (R["hours"][0] <= tod < R["hours"][1]): continue
        day = int((i - start_i) // 24)
        if day != cur_day:
            if cur_day >= 0 and daypnl.get(cur_day, 0) < 0: losing_days += 1
            cur_day, day_start_eq = day, eq
        notional = min(risk * eq / sd, 3.0 * eq)
        worst = eq - notional * (mae + FEE)
        dl = daily_limit(R, losing_days)
        if dl is not None and worst <= day_start_eq * (1 - dl): return False
        if R["maxloss"] is not None and worst <= 1 - R["maxloss"]:
            lives -= 1
            if lives <= 0: return False
            eq = start_eq; day_start_eq = eq; daypnl = {}; low = eq; wins = 0; continue
        low = min(low, worst)
        pnl = notional * (ret - 2 * FEE)
        eq += pnl; ntr += 1; last_side = side; daypnl[day] = daypnl.get(day, 0) + pnl; wins += pnl > 0
        tgt = target_at(R, day)
        if R.get("mirror"): tgt = max(tgt, R["mirror"] * (start_eq - low))
        if eq >= 1 + tgt and ntr >= R.get("min_trades", 0) and wins >= R.get("min_wins", 0):
            prof = eq - start_eq
            if not R["consist"] or max(daypnl.values()) <= 0.4 * prof:
                return True
    return False


def run_gambler(P, hour0, start_i, R, rg):
    """one big trade a day: stop just inside the tightest loss limit (or the risk cap), target = what is left."""
    end = start_i + R["days"] * 24
    eq = R.get("start_eq", 1.0); start_eq = eq; i = start_i; ntr = 0; last_side = 0; losing_days = 0; day = 0
    lives = R.get("lives", 1); low = eq; wins = 0
    while i < end - 2:
        day = (i - start_i) // 24
        if R.get("hours"):                        # wait for the allowed window
            tod = (hour0 + i) % 24
            if not (R["hours"][0] <= tod < R["hours"][1]):
                i += 1; continue
        day_start = eq
        rooms = []
        dl = daily_limit(R, losing_days)
        if dl is not None: rooms.append(dl * day_start)
        if R["maxloss"] is not None: rooms.append(eq - (1 - R["maxloss"]))
        if R["risk"] is not None: rooms.append(R["risk"] * eq)
        if not rooms: rooms.append(0.5 * eq)
        room = 0.9 * min(rooms)
        tgt = target_at(R, day)
        if R.get("mirror"): tgt = max(tgt, R["mirror"] * (start_eq - low))
        remaining = 1 + tgt - eq
        goal = min(remaining, 0.35 * (1 + tgt - start_eq)) + 0.002 if R["consist"] else remaining
        if R.get("side_only"): side = R["side_only"]
        elif R.get("alternate"): side = -last_side if last_side else (1 if rg.random() < 0.5 else -1)
        else: side = 1 if rg.random() < 0.5 else -1
        N = 3.0 * eq; sd = room / N - 2 * FEE
        if sd < 0.002:
            sd = 0.002; N = room / (sd + 2 * FEE)
        j, ret, mae = G.walk(P, i, side, sd, goal / N + 2 * FEE, 24)
        pnl = N * (ret - 2 * FEE); eq += pnl; ntr += 1; last_side = side
        if pnl < 0: losing_days += 1
        wins += pnl > 0
        low = min(low, eq - N * max(0.0, mae - 0.0))
        if R["maxloss"] is not None and eq <= 1 - R["maxloss"]:
            lives -= 1
            if lives <= 0: return False
            eq = start_eq; low = eq; wins = 0; i = (j // 24 + 1) * 24 + (start_i % 24); continue
        if dl is not None and eq <= day_start * (1 - dl): return False
        if eq <= 0: return False
        i = (j // 24 + 1) * 24 + (start_i % 24)
        if eq >= 1 + tgt:
            if wins < R.get("min_wins", 0):
                continue                                  # must keep gambling for more winning trades
            need = R.get("min_trades", 0) - ntr          # tiny filler trades to reach the minimum
            return need <= 0 or (end - i) // 24 * 3 >= need
    return False


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rg = np.random.default_rng(12)
    data = G.load()
    trades = {s: {c: np.array(G.build_trades(P, s, rg), float).reshape(-1, 6) for c, P in data.items()} for s in G.STYLES}
    coins = list(data)
    starts = []
    for _ in range(n):
        c = coins[rg.integers(len(coins))]
        starts.append((c, int(rg.integers(300, len(data[c]["c"]) - 24 * 61))))
    rows = []
    acts = act_rules_easy() if "easy" in sys.argv else act_rules()
    for name, base in acts.items():
        res = {}
        for s in G.STYLES + ["gambler"]:
            ok = []
            for c, i in starts:
                R = spin(base, rg)
                if s == "gambler":
                    ok.append(run_gambler(data[c], data[c]["hour0"], i, R, rg))
                else:
                    ok.append(run_normal(trades[s][c], data[c]["hour0"], i, R))
            res[s] = np.mean(ok)
        normal = np.mean([res[s] for s in ("random", "trend", "meanrev", "breakout")])
        rows.append(dict(act=name, normal=normal, best_style=max(res[s] for s in G.STYLES), gambler=res["gambler"]))
        print(f"  {name:<17} normal {normal*100:5.1f}%  best style {rows[-1]['best_style']*100:5.1f}%  gambler {res['gambler']*100:5.1f}%"
              + "   (" + "  ".join(f"{s} {res[s]*100:.1f}" for s in G.STYLES) + ")", flush=True)
    pd.DataFrame(rows).to_csv(("circus_norules.csv" if F_NORULES else "circus_fun_easy.csv") if "easy" in sys.argv else "circus_fun.csv", index=False)


if __name__ == "__main__":
    main()
