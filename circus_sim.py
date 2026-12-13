#!/usr/bin/env python3
"""
circus_sim.py -- pricing simulator for "Circus" prop-firm challenges (10 Dec 2026).

Every challenge attempt is played on REAL hourly crypto prices (Binance USDT-M perps, Feb 2023 - Sep 2026),
starting at a random day. Trades fill intrabar: stop and target are checked on each hour's high/low (stop first
if both are touched), fees 0.05% per side on notional. Equity is marked at every hourly close.

ACTS (Dante's rules; Knife Thrower made skill-based):
  Tightrope         +10% target, NO max drawdown, 2% daily loss (from the day's start equity), 7 days,
                    leverage cap 20x (assumed platform max)
  Human Cannonball  +30% target, NO drawdown, max 3x leverage, 14 days
  Ringmaster        +100% target (double), NO drawdown, max 3x leverage, 30 days
  Knife Thrower     +10% before -5% (static, from the start), at least 5 trades, max 1% risk per trade, 30 days
"No drawdown" = the account only fails at expiry or if it is wiped out (equity <= 0).

TRADER TYPES:
  random      2 trades a day max, random coin from 12 majors, random side, stop 1.5 x ATR(14, 1h), target 2x the
              stop, max 24h; 1% risk per trade (capped by the act's leverage)
  trend       same, but trades in the direction of the coin's 7-day move (a simple 'skilled' style)
  aggressive  same as random with 3% risk per trade (or the act's cap)
  exploiter   the best rule-gaming plan for that act (see EXPLOITS below), on volatile coins
EXPLOITS:
  Tightrope   one max-leverage trade a day: stop at -1.8% equity (inside the 2% daily limit), target = the rest of
              the +10%; 7 attempts at roughly 1:5 odds
  Cannonball  3x all-in on one volatile coin at the start, random side, no stop: hold until +30% or expiry
  Ringmaster  same, to +100%
  Knife       1% risk trades with a 10R target (one win = +10%): 5 losses allowed before -5%

FUNDED PHASE (what a pass costs the firm): the same trader keeps trading for 90 days on a funded account under the
act's loss rules plus a 10% static max loss (so 'no drawdown' accounts can still end). Every 30 days the trader is
paid 80% of profit above the starting balance and the balance resets. Firm cost per pass = total payouts.
OUTPUT per act and trader type: pass rate, median days to pass, average payout per passed trader (% of account),
cost per challenge sold = pass rate x payout, break-even fee (% of account; x100 = $ per $10k account).
USAGE  python3 circus_sim.py [attempts per cell, default 1500]
"""
import math, os, sys
import numpy as np, pandas as pd

FEE = 0.0005
MAJORS = "ETH SOL XRP DOGE ADA AVAX LINK BNB LTC DOT NEAR SUI".split()
VOLATILE = "1000PEPE WIF BONK PEPE FARTCOIN MOODENG POPCAT PNUT TRUMP VIRTUAL SUI DOGE".split()
ACTS = {
    "Tightrope":        dict(target=0.10, daily=0.02, maxloss=None, lev=20.0, days=7,  min_trades=0, risk_cap=None),
    "Human Cannonball": dict(target=0.30, daily=None, maxloss=None, lev=3.0,  days=14, min_trades=0, risk_cap=None),
    "Ringmaster":       dict(target=1.00, daily=None, maxloss=None, lev=3.0,  days=30, min_trades=0, risk_cap=None),
    "Knife Thrower":    dict(target=0.10, daily=None, maxloss=0.05, lev=20.0, days=30, min_trades=5, risk_cap=0.01),
}


def load():
    data = {}
    for coin in set(MAJORS + VOLATILE):
        p = f"taker_data/{coin}_1h.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, usecols=["open_time", "open", "high", "low", "close"])
        d.index = pd.to_datetime(d.open_time, unit="ms"); d = d.sort_index()
        d = d[~d.index.duplicated()].drop(columns="open_time").astype(float)
        d = d[(d > 0).all(axis=1)]
        idx = pd.date_range(d.index[0], d.index[-1], freq="1h")
        d = d.reindex(idx).ffill()
        o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
        pc = np.r_[c[0], c[:-1]]
        tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
        atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
        mom = c / np.r_[np.full(168, np.nan), c[:-168]] - 1
        data[coin] = dict(t=d.index, o=o, h=h, l=l, c=c, atr=atr, mom=mom)
    return data


class Account:
    """one challenge or funded account, hour by hour."""

    def __init__(self, rules, funded=False):
        self.r, self.funded = rules, funded
        self.eq, self.day_start, self.peak_base = 1.0, 1.0, 1.0
        self.trades, self.failed, self.passed, self.paid = 0, False, False, 0.0

    def check(self, eq_low, eq_close):
        """apply loss rules on the hour's worst equity, then target on the close."""
        r = self.r
        if eq_low <= 0:
            self.failed = True; return
        if r["daily"] is not None and eq_low <= self.day_start * (1 - r["daily"]):
            self.failed = True; return
        ml = r["maxloss"] if not self.funded else min(r["maxloss"] or 0.10, 0.10)
        if ml is not None and eq_low <= 1 - ml:
            self.failed = True; return
        if not self.funded and eq_close >= 1 + r["target"] and self.trades >= r["min_trades"]:
            self.passed = True


def trade(acct, P, i, side, stop, target, notional, max_hold, end):
    """open at the open of hour i; walk hours until stop / target / max_hold / end / rule breach.
    Returns the hour index after the trade."""
    e = P["o"][i]
    acct.eq -= FEE * notional
    acct.trades += 1
    j = i
    last = min(end, i + max_hold)
    while j < last and not acct.failed and not acct.passed:
        h, l, c = P["h"][j], P["l"][j], P["c"][j]
        worst = l if side > 0 else h
        eq_low = acct.eq + notional * side * (worst / e - 1)
        hit_stop = stop is not None and ((l <= stop) if side > 0 else (h >= stop))
        hit_tgt = target is not None and ((h >= target) if side > 0 else (l <= target))
        if hit_stop:
            px = (min(stop, P["o"][j]) if side > 0 else max(stop, P["o"][j])) if j > i else stop
            acct.eq += notional * side * (px / e - 1) - FEE * notional
            acct.check(acct.eq, acct.eq)
            return j + 1
        acct.check(eq_low, acct.eq + notional * side * (c / e - 1))
        if acct.failed:
            acct.eq = max(0.0, eq_low)
            return j + 1
        if hit_tgt:
            acct.eq += notional * side * (target / e - 1) - FEE * notional
            acct.check(acct.eq, acct.eq)
            return j + 1
        if acct.passed:                      # target reached on mark-to-market: close at this close
            acct.eq += notional * side * (c / e - 1) - FEE * notional
            return j + 1
        j += 1
        if (j - 0) % 24 == 0:
            pass
    px = P["c"][min(j, len(P["c"]) - 1) - 1] if j > i else e
    acct.eq += notional * side * (px / e - 1) - FEE * notional
    acct.check(acct.eq, acct.eq)
    return j


def play(acct, data, kind, start, hours, rg):
    """one trader of `kind` on `acct` for `hours` hours from `start` (a timestamp at 00:00)."""
    r = acct.r
    pool = VOLATILE if kind == "exploiter" else MAJORS
    pool = [p for p in pool if p in data and data[p]["t"][0] <= start and data[p]["t"][-1] >= start + pd.Timedelta(hours=hours + 1)]
    if not pool:
        return False
    end_time = start + pd.Timedelta(hours=hours)
    hour = 0
    day_trades = 0; cur_day = -1
    held_all_in = False
    while hour < hours and not acct.failed and not acct.passed:
        day = hour // 24
        if day != cur_day:
            cur_day, day_trades = day, 0
            acct.day_start = acct.eq
        coin = pool[rg.integers(len(pool))]
        P = data[coin]
        i = int(np.searchsorted(P["t"].values, (start + pd.Timedelta(hours=hour)).to_datetime64()))
        end = int(np.searchsorted(P["t"].values, end_time.to_datetime64()))
        if i >= end - 1:
            break
        e = P["o"][i]; atr = P["atr"][i - 1] if i > 0 else P["atr"][i]
        if kind == "exploiter":
            name = acct.act
            side = 1 if rg.random() < 0.5 else -1
            if name == "Tightrope":
                if day_trades >= 1:
                    hour = (day + 1) * 24; continue
                lev = getattr(acct, "xlev", 5.0)
                N = lev * acct.eq
                loss_room = 0.018 * acct.day_start - 2 * FEE * N   # keep fees inside the 2% daily limit
                if loss_room <= 0:
                    acct.failed = True; break
                stop = e * (1 - side * loss_room / N)
                need = (1 + r["target"]) * 1.001 - acct.eq + 2 * FEE * N
                tgt = e * (1 + side * need / N)
                nxt = trade(acct, P, i, side, stop, tgt, N, 24 - hour % 24, end)
                day_trades += 1
                hour = (day + 1) * 24
                continue
            if name in ("Human Cannonball", "Ringmaster") or (acct.funded and name in ("Human Cannonball", "Ringmaster")):
                if held_all_in:
                    break
                N = r["lev"] * acct.eq
                tgt = e * (1 + side * (r["target"] * 1.001 if not acct.funded else 10) / r["lev"])
                trade(acct, P, i, side, None, tgt, N, hours, end)
                held_all_in = True
                break
            if name == "Knife Thrower":
                stop = e * (1 - side * 1.0 * atr / e)
                tgt = e * (1 + side * 10 * atr / e)
                risk = 0.01 * acct.eq
                N = min(risk / (atr / e), r["lev"] * acct.eq)
                nxt = trade(acct, P, i, side, stop, tgt, N, 24 * 7, end)
                hour += max(1, nxt - i)
                continue
        # disciplined traders: up to 2 trades a day
        if day_trades >= 2:
            hour = (day + 1) * 24; continue
        if kind == "trend":
            m = P["mom"][i - 1] if i > 0 else np.nan
            if not np.isfinite(m) or m == 0:
                hour += 1; continue
            side = 1 if m > 0 else -1
        else:
            side = 1 if rg.random() < 0.5 else -1
        sd = 1.5 * atr / e
        risk_frac = 0.03 if kind == "aggressive" else 0.01
        if r["risk_cap"] is not None:
            risk_frac = min(risk_frac, r["risk_cap"])
        N = min(risk_frac * acct.eq / sd, r["lev"] * acct.eq)
        nxt = trade(acct, P, i, side, e * (1 - side * sd), e * (1 + side * 2 * sd), N, 24, end)
        day_trades += 1
        hour += max(1, nxt - i) + int(rg.integers(0, 6))   # a pause between trades
    return True


def funded_cost(data, act, kind, start, rg):
    """payouts to a passed trader over 90 funded days (80% split, paid and reset every 30 days)."""
    paid = 0.0
    for cycle in range(3):
        a = Account(ACTS[act], funded=True); a.act = act
        play(a, data, kind, start + pd.Timedelta(days=30 * cycle), 30 * 24, rg)
        if a.failed:
            break
        if a.eq > 1:
            paid += 0.8 * (a.eq - 1)
    return paid


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    rg = np.random.default_rng(10)
    data = load()
    t0 = max(data[c]["t"][0] for c in MAJORS if c in data) + pd.Timedelta(days=8)
    t1 = min(data[c]["t"][-1] for c in MAJORS if c in data) - pd.Timedelta(days=125)
    days = pd.date_range(t0.normalize(), t1.normalize(), freq="1D")
    print(f"{len(data)} coins, challenge start days {days[0].date()} -> {days[-1].date()}, {n} attempts per cell\n")
    rows = []
    for act, rules in ACTS.items():
        for kind in ("random", "trend", "aggressive", "exploiter"):
            passes, pdays, pays = 0, [], []
            for _ in range(n):
                start = days[rg.integers(len(days))]
                a = Account(rules); a.act = act
                play(a, data, kind, start, rules["days"] * 24, rg)
                if a.passed:
                    passes += 1
                    pays.append(funded_cost(data, act, kind, start + pd.Timedelta(days=rules["days"]), rg))
            pr = passes / n
            pay = float(np.mean(pays)) if pays else 0.0
            rows.append((act, kind, pr, pay, pr * pay))
            print(f"  {act:<17} {kind:<10} pass {pr*100:5.1f}%   payout per pass {pay*100:5.1f}% of account"
                  f"   cost per challenge {pr*pay*100:5.2f}%  -> break-even fee ${pr*pay*10000:,.0f} per $10k account", flush=True)
        print()
    # Tightrope exploiter leverage sweep
    for xl in (2.0, 3.0, 5.0, 10.0):
        p = 0
        for _ in range(n):
            a = Account(ACTS["Tightrope"]); a.act = "Tightrope"; a.xlev = xl
            play(a, data, "exploiter", days[rg.integers(len(days))], 7 * 24, rg)
            p += a.passed
        print(f"  Tightrope exploiter at {xl:.0f}x: pass {p/n*100:5.1f}%")
    # HEDGE-PAIR exploit: buy two challenges, all-in long on one and short on the other, same coin, same hour.
    # One side passes if price ever moves target/lev in either direction (hourly highs/lows) before expiry.
    print("\n  Hedge pair (two accounts, opposite sides, all-in at the act's max leverage, volatile coins):")
    for act in ("Human Cannonball", "Ringmaster", "Tightrope"):
        r = ACTS[act]; lev = r["lev"] if act != "Tightrope" else 5.0
        move = r["target"] / lev + 2 * FEE
        if act == "Tightrope":
            move = r["target"] / lev
        hit = 0; tot = 0
        for _ in range(n):
            coin = VOLATILE[rg.integers(len(VOLATILE))]
            if coin not in data: continue
            P = data[coin]; st = days[rg.integers(len(days))]
            i = int(np.searchsorted(P["t"].values, st.to_datetime64())); j = i + r["days"] * 24
            if i < 1 or j >= len(P["c"]): continue
            e = P["o"][i]; tot += 1
            hi = P["h"][i:j].max() / e - 1; lo = 1 - P["l"][i:j].min() / e
            if act == "Tightrope":   # the losing side hits the 2% daily limit after a 0.4% move: only same-day moves count
                hi = P["h"][i:i+24].max() / e - 1; lo = 1 - P["l"][i:i+24].min() / e
            hit += (hi >= move) or (lo >= move)
        print(f"    {act:<17} one of the pair passes {hit/max(tot,1)*100:5.1f}% (needs a {move*100:.1f}% move)")
    pd.DataFrame(rows, columns=["act", "trader", "pass_rate", "payout_per_pass", "cost_per_challenge"]).to_csv("circus_results.csv", index=False)


if __name__ == "__main__":
    main()
