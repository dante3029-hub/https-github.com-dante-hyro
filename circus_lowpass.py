#!/usr/bin/env python3
"""
circus_lowpass.py -- Circus acts that SOUND easy but have low pass rates, under Dante's rules (20 Dec 2026):
no consistency rule, no risk-per-trade cap. Real 1h prices 2023-26 (circus_grid data), fees 0.05%/side, 3x leverage cap.

ACTS (pitch -> catch)
  No Clock        "No time limit"            +10%, 365 days, 4% static max loss
  Ratchet         "Low +8% target"           +8%, 60 days, 5% max loss that trails your equity high (never stops trailing)
  Melting Ice     "8% max loss"              +8%, 45 days, max loss starts 8% and shrinks 1% a week (min 3%)
  Hot Streak      "Only +3%!"                +3% AND 5 green days in a row, 45 days, 6% max loss
  Green Days      "Only +5%"                 +5% AND 8 profitable days, 45 days, 6% max loss
  Daredevil       "No daily limit, 10% DD"   +20%, 60 days, 10% static max loss
  Tightrope Pro   "No max loss at all"       +6%, 45 days, 1.5% daily loss limit, no max loss
  Glass Cannon    "Only +6%, 8% max loss"    +6%, 45 days, 8% max loss -- but once you are up 3%, the floor jumps to 2% below your high
STYLES  random / trend / meanrev / breakout (circus_grid trade lists) at 1% risk ("normal") and 0.5% risk ("careful");
        gambler: one big trade a day sized just inside the tightest limit, aiming at the rest of the target; on acts that
        need green days / streaks it first farms tiny 0.5%-risk 1:1 trades (one a day) until the count is met.
USAGE  python3 circus_lowpass.py [attempts, default 3000] [set2|set3]
SET 2  Green Days 12/15, Sharpshooter (>=20 trades, >=55% winners), Speed Limit (profit above +1.5%/day not counted),
       Speed Limit Pro (+1%/day, 5% max loss), Hot Streak 3. Gambler farms 1:3 high-hit-rate trades for the win-rate act.
"""
import sys
import numpy as np, pandas as pd
import circus_grid as G

FEE = G.FEE
LEV = 3.0

ACTS = {
    "No Clock":      dict(target=0.10, days=365, maxloss=0.04),
    "Ratchet":       dict(target=0.08, days=60, trail=0.05),
    "Melting Ice":   dict(target=0.08, days=45, melt=(0.08, 0.01, 0.03)),
    "Hot Streak":    dict(target=0.03, days=45, maxloss=0.06, streak=5),
    "Green Days":    dict(target=0.05, days=45, maxloss=0.06, green=8),
    "Daredevil":     dict(target=0.20, days=60, maxloss=0.10),
    "Tightrope Pro": dict(target=0.06, days=45, daily=0.015),
    "Glass Cannon":  dict(target=0.06, days=45, maxloss=0.08, glass=(0.03, 0.02)),
}
ACTS2 = {   # set 2: rules that count repetition, the only kind left that can slow bold bettors without a risk cap
    "Green Days 12":   dict(target=0.05, days=45, maxloss=0.06, green=12),
    "Green Days 15":   dict(target=0.06, days=60, maxloss=0.06, green=15),
    "Sharpshooter":    dict(target=0.05, days=45, maxloss=0.06, winrate=(20, 0.55)),
    "Speed Limit":     dict(target=0.06, days=45, maxloss=0.06, speed=0.015),
    "Speed Limit Pro": dict(target=0.08, days=45, maxloss=0.05, speed=0.01),
    "Hot Streak 3":    dict(target=0.05, days=45, maxloss=0.06, streak=3),
}
ACTS3 = {   # set 3: repetition rules tuned toward ~5-15% normal pass rates
    "Green Days Hard":  dict(target=0.08, days=60, maxloss=0.05, green=15),
    "Green Days 20":    dict(target=0.06, days=60, maxloss=0.05, green=20),
    "Speed Limit 60":   dict(target=0.08, days=60, maxloss=0.06, speed=0.015),
    "Speed + Green":    dict(target=0.06, days=45, maxloss=0.06, speed=0.02, green=8),
    "Speed Limit 2%":   dict(target=0.06, days=30, maxloss=0.06, speed=0.02),
}


class Acct:
    """account state + every rule; floor() is the equity level that kills the account right now."""
    def __init__(s, R):
        s.R = R; s.eq = 1.0; s.hwm = 1.0; s.cur_day = -1; s.day_start = 1.0; s.daypnl = {}; s.streak = 0
        s.armed = False; s.ntr = 0; s.nwin = 0

    def new_day(s, day):
        if day != s.cur_day:
            if s.cur_day >= 0:
                p = s.daypnl.get(s.cur_day, 0.0)
                if p > 0: s.streak += 1
                elif p < 0: s.streak = 0
            s.cur_day = day; s.day_start = s.eq

    def floor(s, day):
        R = s.R; f = -1e9
        if R.get("maxloss") is not None: f = max(f, 1 - R["maxloss"])
        if R.get("trail"): f = max(f, s.hwm - R["trail"])
        if R.get("melt"):
            a, b, m = R["melt"]; f = max(f, 1 - max(m, a - b * (day // 7)))
        if R.get("glass") and s.armed: f = max(f, s.hwm - R["glass"][1])
        if R.get("daily"): f = max(f, s.day_start * (1 - R["daily"]))
        return f

    def book(s, pnl, day):
        s.ntr += 1; s.nwin += pnl > 0
        if s.R.get("speed"):                      # profit above the daily cap is not credited
            room_up = s.day_start * (1 + s.R["speed"]) - s.eq
            pnl = min(pnl, max(room_up, 0.0)) if pnl > 0 else pnl
        s.eq += pnl; s.daypnl[day] = s.daypnl.get(day, 0.0) + pnl
        s.hwm = max(s.hwm, s.eq)
        if s.R.get("glass") and s.eq >= 1 + s.R["glass"][0]: s.armed = True

    def counts_ok(s):
        R = s.R
        if R.get("green") and sum(1 for v in s.daypnl.values() if v > 0) < R["green"]: return False
        if R.get("streak"):
            cur = s.streak + (1 if s.daypnl.get(s.cur_day, 0.0) > 0 else 0)
            if s.daypnl.get(s.cur_day, 0.0) < 0: cur = 0
            if cur < R["streak"]: return False
        if R.get("winrate"):
            n, w = R["winrate"]
            if s.ntr < n or s.nwin < w * s.ntr: return False
        return True

    def passed(s):
        return s.eq >= 1 + s.R["target"] and s.counts_ok()


def run_normal(tr, start_i, R, risk):
    hours = R["days"] * 24
    lo = np.searchsorted(tr[:, 0], start_i); hi = np.searchsorted(tr[:, 1], start_i + hours, side="right")
    A = Acct(R)
    for k in range(lo, hi):
        i, j, side, sd, ret, mae = tr[k]
        day = int((i - start_i) // 24); A.new_day(day)
        notional = min(risk * A.eq / sd, LEV * A.eq)
        if A.eq - notional * (mae + FEE) <= A.floor(day): return False
        A.book(notional * (ret - 2 * FEE), int((j - start_i) // 24) if False else day)
        if A.passed(): return True
    return False


def run_gambler(P, start_i, R, rg):
    end = start_i + R["days"] * 24; i = start_i; A = Acct(R)
    need_counts = bool(R.get("green") or R.get("streak") or R.get("winrate"))
    while i < end - 2:
        day = (i - start_i) // 24; A.new_day(day)
        room = A.eq - A.floor(day)
        if room <= 0: return False
        side = 1 if rg.random() < 0.5 else -1
        farming = need_counts and not A.counts_ok() and not (A.R.get("streak") and False)
        if farming and A.eq < 1 + R["target"] + 0.01 or (need_counts and not A.counts_ok()):
            # farm: small 1:1 trade, risk 0.5% (or less if room is thin)
            r = min(0.005 * A.eq, 0.5 * room); N = min(LEV * A.eq, r / 0.01); sd = r / N - 2 * FEE if N > 0 else 0.01
            sd = max(sd, 0.002); tp = sd / 3 if R.get("winrate") else sd   # win-rate acts: farm high-hit-rate 1:3 trades
        else:
            remaining = 1 + R["target"] - A.eq
            N = LEV * A.eq; sd = 0.9 * room / N - 2 * FEE
            if sd < 0.002: sd = 0.002; N = 0.9 * room / (sd + 2 * FEE)
            tp = max(remaining, 0.0005) / N + 2 * FEE
        j, ret, mae = G.walk(P, i, side, sd, tp, 24)
        if A.eq - N * (mae + FEE) <= A.floor(day) and ret < 0 and mae >= sd: return False
        A.book(N * (ret - 2 * FEE), day)
        if A.eq <= A.floor(day): return False
        if A.passed(): return True
        i = (j // 24 + 1) * 24 + (start_i % 24)
    return False


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rg = np.random.default_rng(20)
    data = G.load()
    styles = ["random", "trend", "meanrev", "breakout"]
    trades = {s: {c: np.array(G.build_trades(P, s, rg), float).reshape(-1, 6) for c, P in data.items()} for s in styles}
    coins = list(data)
    starts = []
    for _ in range(n):
        c = coins[rg.integers(len(coins))]
        starts.append((c, int(rg.integers(300, len(data[c]["c"]) - 24 * 366))))
    rows = []
    for name, R in (ACTS3 if "set3" in sys.argv else ACTS2 if "set2" in sys.argv else ACTS).items():
        res = {}
        for s in styles:
            for risk, tag in ((0.01, ""), (0.005, " careful")):
                res[s + tag] = np.mean([run_normal(trades[s][c], i, R, risk) for c, i in starts])
        res["gambler"] = np.mean([run_gambler(data[c], i, R, rg) for c, i in starts])
        normal = np.mean([res[s] for s in styles])
        best = max(v for k, v in res.items() if k != "gambler")
        rows.append(dict(act=name, normal=normal, best_style=best, gambler=res["gambler"]))
        print(f"  {name:<14} normal {normal*100:5.1f}%  best {best*100:5.1f}%  gambler {res['gambler']*100:5.1f}%   ("
              + "  ".join(f"{k} {v*100:.1f}" for k, v in res.items() if k != 'gambler') + ")", flush=True)
    pd.DataFrame(rows).to_csv("circus_lowpass3.csv" if "set3" in sys.argv else "circus_lowpass2.csv" if "set2" in sys.argv else "circus_lowpass.csv", index=False)


if __name__ == "__main__":
    main()
