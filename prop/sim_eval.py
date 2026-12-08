#!/usr/bin/env python3
"""
prop/sim_eval.py -- how fast and how safely can the book pass a Hyro 2-step at each leverage?

Inputs: results/eval_inputs.csv (prop/build_inputs.py): daily returns of trend3, carry, momentum and
the 12h Supertrend+structure sleeve, 2023-26. Combined at equal risk (each leg scaled to the same
vol), then the whole portfolio scaled to a target volatility.

PLANNING RETURNS: the portfolio's average daily return is HALVED (live trading typically earns
about half a backtest). Volatility is kept. Every result below uses planning returns unless the
row says "backtest".

Paths: 5,000 block-bootstrap paths (10-day blocks keep streaks and volatility clusters), max 365
days each (Hyro has no time limit; a year is where we stop counting).

Each day, the governor's rules (prop/governor.py, prop/accounts.py, same numbers):
  leverage   L = target_vol x multiplier, multiplier = drawdown scaling x near-target cut
  safety cap ("safe" rows): L also limited so a 4-sigma day can't take equity past the daily guard
             -- what the governor's stop budget does in live trading. "extreme" rows skip this cap.
  intraday   the day's low is modelled as 1.3x a down day (or -0.3 sigma on an up day); if that low
             crosses a guard the position is flattened at the guard, with 25% of the remaining move
             as slippage. If the realised loss is past a firm limit (5% daily of initial, 10% static)
             the account is BUST.
  pass       equity >= +10%, >= 5 trading days, best day <= 40% of total profit (else keep trading
             at half size until it is).
Sanity row: a zero-edge strategy (returns with mean removed) -- should pass ~50% at high leverage.

USAGE  python3 prop/sim_eval.py [results/eval_inputs_v2.csv]
"""
import math, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prop.accounts import HYRO_2STEP_P1 as R, EVAL as M

N_PATHS, MAX_DAYS, BLOCK = 5000, 365, 10
K_SIGMA, INTRADAY, SLIP_FRAC = 4.0, 1.3, 0.25


def portfolio(df):
    z = df / df.std()                                   # equal risk per leg
    p = z.mean(axis=1)
    return (p / (p.std() * math.sqrt(365))).to_numpy()  # unit = 100% annual vol


def simulate(u, target_vol, safe=True, edge="planning", rg=None):
    """returns dict of pass/bust/unfinished shares and median days to pass."""
    mu = u.mean()
    if edge == "planning":
        u = u - mu / 2
    elif edge == "zero":
        u = u - mu
    sig_d = u.std()
    init = R.initial_balance; tgt = init * (1 + R.profit_target)
    floor_tot = init * (1 - R.max_loss); guard_tot = floor_tot + (1 - M.dd_guard) * init * R.max_loss
    d_lim = R.daily_loss * init
    n = len(u); nb = MAX_DAYS // BLOCK + 2
    out = {"pass": 0, "bust": 0, "unfinished": 0, "days": [], "lev": []}
    for _ in range(N_PATHS):
        starts = rg.integers(0, n - BLOCK, nb)
        path = np.concatenate([u[s:s + BLOCK] for s in starts])[:MAX_DAYS]
        eq = init; days_traded = 0; day_pnls = []; res = "unfinished"
        for t, r in enumerate(path):
            start = eq
            d_guard = start - M.daily_guard * d_lim; d_floor = start - d_lim
            # multiplier
            span = M.dd_guard * init * R.max_loss
            mult = min(1.0, max(M.dd_scaling_floor, (eq - guard_tot) / span))
            progress = (eq - init) / (tgt - init)
            consistency_hold = eq >= tgt
            if progress >= M.near_target_from or consistency_hold:
                mult *= M.near_target_mult
            lev = target_vol * mult / (sig_d * math.sqrt(365)) * sig_d * math.sqrt(365)   # = target_vol*mult in unit terms
            if safe:
                room = min(eq - d_guard, eq - guard_tot) / eq
                lev = min(lev, room / (K_SIGMA * sig_d))
                if progress >= M.near_target_from:
                    lev = min(lev, max(0.0, (eq - (init + 0.5 * (tgt - init))) / eq) / (K_SIGMA * sig_d))
            lev = max(lev, 0.0)
            out["lev"].append(lev)
            ret = lev * r
            low = INTRADAY * ret if ret < 0 else -0.3 * lev * sig_d
            low_eq = start * (1 + low)
            guard = max(d_guard, guard_tot)
            if low_eq <= guard:
                realised = guard - SLIP_FRAC * (guard - low_eq)
                if realised <= d_floor or realised <= floor_tot:
                    res = "bust"; break
                eq = realised
            else:
                eq = start * (1 + ret)
                if eq <= floor_tot or eq <= d_floor:
                    res = "bust"; break
            if lev > 0:
                days_traded += 1
            day_pnls.append(eq - start)
            if eq >= tgt and days_traded >= R.min_trading_days:
                total = eq - init; best = max(day_pnls)
                if best <= R.consistency * total:
                    res = "pass"; out["days"].append(t + 1); break
            if eq <= guard_tot:          # max-loss guard: halted (not a firm breach, but the eval is over)
                res = "halted"; break
        out[res if res != "halted" else "bust_guard"] = out.get(res if res != "halted" else "bust_guard", 0) + 1
    return out


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "results/eval_inputs.csv"
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), name),
                     index_col=0, parse_dates=True)
    u = portfolio(df)
    sr = u.mean() / u.std() * math.sqrt(365)
    print(f"portfolio ({' + '.join(df.columns)}, equal risk): backtest Sharpe {sr:.2f}, planning {sr/2:.2f}")
    print(f"{N_PATHS} paths x up to {MAX_DAYS} days, Hyro 2-step phase 1 rules\n")
    hdr = f"{'run':<34}{'pass':>7}{'firm breach':>13}{'guard stop':>12}{'not done':>10}{'median days':>13}{'fastest 10%':>13}"
    print(hdr); print("-" * len(hdr))
    rows = [("backtest", True, v) for v in (0.30,)] + \
           [("planning", True, v) for v in (0.08, 0.15, 0.20, 0.30, 0.45, 0.60)] + \
           [("planning", False, v) for v in (0.30, 0.45, 0.60)] + \
           [("zero", False, v) for v in (0.30, 0.60)]
    for edge, safe, v in rows:
        o = simulate(u, v, safe=safe, edge=edge, rg=np.random.default_rng(int(v * 1000) + safe))
        days = np.array(o["days"])
        label = f"{edge} {'safe' if safe else 'extreme'} @ {v*100:.0f}% vol"
        med = f"{np.median(days):.0f}" if len(days) else "-"
        fast = f"{np.percentile(days, 10):.0f}" if len(days) else "-"
        print(f"{label:<34}{o['pass']/N_PATHS*100:6.1f}%{o['bust']/N_PATHS*100:12.1f}%{o.get('bust_guard',0)/N_PATHS*100:11.1f}%"
              f"{o['unfinished']/N_PATHS*100:9.1f}%{med:>13}{fast:>13}")
    print("\nfirm breach = a Hyro limit broken (account lost); guard stop = bot halted itself at 85% of max loss "
          "(account kept, eval effectively failed); not done = still trading after a year")


if __name__ == "__main__":
    main()
