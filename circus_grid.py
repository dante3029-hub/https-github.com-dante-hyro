#!/usr/bin/env python3
"""
circus_grid.py -- search challenge rules for Circus: which rule sets give the LOWEST pass rates? (11 Dec 2026)

Data: real 1h prices (taker_data), Binance USDT-M perps, 2023-2026. Fees 0.05% per side.

TRADER STYLES (trade lists precomputed once per coin, one position at a time, intrabar stop/target on 1h high/low):
  random     random side every ~12h, stop 1.5 ATR, target 3 ATR, max 24h
  trend      side = sign of the 7-day move, same exits                (like the trend ideas we tested)
  meanrev    fade the last 24h move, same exits                       (like the reversal / pattern ideas)
  breakout   close breaks the 24h high/low, same exits                (like the structure / BOS ideas)
  supertrend 4h ST(10,3) flip, stop at the line, exit on the opposite flip (closest to Dante's system)
  gambler    rule-gamer: one big trade a day at up to 3x (or the cap), stop just inside the loss limits, target =
             what is left of the goal (or 35% of the goal a day when a consistency rule exists); all-in with no stop
             when there are no loss limits
Normal styles risk 1% of equity per trade (or the rule's risk cap if lower), notional capped by the leverage cap.

RULE GRID: target, daily loss limit, static max loss, risk cap per trade, leverage cap, days, min trading days,
consistency (best day <= 40% of total profit at pass time).

USAGE  python3 circus_grid.py [attempts per cell, default 300]   -> circus_grid.csv + printed summary
"""
import itertools, os, sys
import numpy as np, pandas as pd

FEE = 0.0005
COINS = "ETH SOL XRP DOGE ADA AVAX LINK BNB LTC DOT NEAR SUI 1000PEPE WIF BONK".split()
STYLES = ["random", "trend", "meanrev", "breakout", "supertrend"]


def load():
    data = {}
    for coin in COINS:
        p = f"taker_data/{coin}_1h.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, usecols=["open_time", "open", "high", "low", "close"])
        d.index = pd.to_datetime(d.open_time, unit="ms"); d = d.sort_index()
        d = d[~d.index.duplicated()].drop(columns="open_time").astype(float)
        d = d[(d > 0).all(axis=1)]
        d = d.reindex(pd.date_range(d.index[0], d.index[-1], freq="1h")).ffill()
        o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
        pc = np.r_[c[0], c[:-1]]
        tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
        atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
        data[coin] = dict(t=d.index, hour0=int(d.index[0].value // 3_600_000_000_000), o=o, h=h, l=l, c=c, atr=atr)
    return data


def walk(P, i, side, stopd, tgtd, max_h):
    """enter at open[i]; first hour where stop or target is touched (stop first). Returns exit_idx, ret, mae."""
    e = P["o"][i]; j1 = min(len(P["c"]), i + max_h)
    h, l = P["h"][i:j1], P["l"][i:j1]
    if side > 0:
        adv = 1 - l / e; fav = h / e - 1
    else:
        adv = h / e - 1; fav = 1 - l / e
    s_hit = np.nonzero(adv >= stopd)[0] if stopd is not None else np.array([], int)
    t_hit = np.nonzero(fav >= tgtd)[0] if tgtd is not None else np.array([], int)
    ks = s_hit[0] if len(s_hit) else 10**9
    kt = t_hit[0] if len(t_hit) else 10**9
    if ks <= kt and ks < 10**9:
        k = ks; ret = -stopd
    elif kt < 10**9:
        k = kt; ret = tgtd
    else:
        k = len(h) - 1; ret = side * (P["c"][i + k] / e - 1)
    mae = float(adv[:k + 1].max()) if k >= 0 else 0.0
    return i + k, ret, max(mae, -ret)


def supertrend_dir(h, l, c, n=10, m=3.0):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    mid = (h + l) / 2; ub = mid + m * atr; lb = mid - m * atr
    fu, fl = ub.copy(), lb.copy(); d = np.ones(len(c)); line = fl.copy()
    for k in range(1, len(c)):
        fu[k] = ub[k] if (ub[k] < fu[k - 1] or c[k - 1] > fu[k - 1]) else fu[k - 1]
        fl[k] = lb[k] if (lb[k] > fl[k - 1] or c[k - 1] < fl[k - 1]) else fl[k - 1]
        d[k] = 1 if c[k] > fu[k - 1] else (-1 if c[k] < fl[k - 1] else d[k - 1])
        line[k] = fl[k] if d[k] > 0 else fu[k]
    return d, line


def build_trades(P, style, rg):
    """sequential trade list for one coin: arrays of entry hour, exit hour, side, stop dist, ret, mae (price fractions)."""
    n = len(P["c"]); out = []
    c, atr = P["c"], P["atr"]
    if style == "supertrend":
        t = P["t"]
        df = pd.DataFrame({"h": P["h"], "l": P["l"], "c": c}, index=t)
        g = df.resample("4h").agg({"h": "max", "l": "min", "c": "last"}).dropna()
        d, line = supertrend_dir(g.h.to_numpy(), g.l.to_numpy(), g.c.to_numpy())
        flips = np.nonzero(d[1:] != d[:-1])[0] + 1
        idx_of = {ts: k for k, ts in enumerate(t)}
        busy = -1
        for f in flips:
            ts_close = g.index[f] + pd.Timedelta(hours=4)
            i = idx_of.get(ts_close)
            if i is None or i <= busy or i >= n - 2:
                continue
            side = int(d[f]); e = P["o"][i]
            stopd = max(abs(e - line[f]) / e, 0.003)
            nxt = flips[flips > f]
            max_h = n - i - 1
            if len(nxt):
                j_ts = g.index[nxt[0]] + pd.Timedelta(hours=4)
                max_h = max(1, int((j_ts - t[i]) / pd.Timedelta(hours=1)))
            j, ret, mae = walk(P, i, side, stopd, None, min(max_h, 24 * 30))
            out.append((i, j, side, stopd, ret, mae)); busy = j
        return out
    i = 200
    while i < n - 30:
        side = 0
        if style == "random":
            side = 1 if rg.random() < 0.5 else -1
        elif style == "trend":
            m = c[i - 1] / c[i - 169] - 1; side = 1 if m > 0 else -1
        elif style == "meanrev":
            m = c[i - 1] / c[i - 25] - 1; side = -1 if m > 0 else 1
        elif style == "breakout":
            hi = P["h"][i - 25:i - 1].max(); lo = P["l"][i - 25:i - 1].min()
            side = 1 if c[i - 1] > hi else (-1 if c[i - 1] < lo else 0)
            if side == 0:
                i += 1; continue
        e = P["o"][i]; sd = max(1.5 * atr[i - 1] / e, 0.002)
        j, ret, mae = walk(P, i, side, sd, 2 * sd, 24)
        out.append((i, j, side, sd, ret, mae))
        i = j + 1 + (int(rg.integers(6, 18)) if style in ("random", "trend", "meanrev") else 0)
    return out


def run_normal(tr, start_i, hours, R):
    """play one challenge from a coin's trade list. tr: array rows (i, j, side, stopd, ret, mae)."""
    lo = np.searchsorted(tr[:, 0], start_i); hi = np.searchsorted(tr[:, 1], start_i + hours, side="right")
    eq = 1.0; day_start_eq = 1.0; cur_day = -1; days = set(); daypnl = {}
    risk = 0.01 if R["risk"] is None else min(0.01, R["risk"])
    for k in range(lo, hi):
        i, j, side, sd, ret, mae = tr[k]
        day = int((i - start_i) // 24)
        if day != cur_day:
            cur_day, day_start_eq = day, eq
        notional = min(risk * eq / sd, R["lev"] * eq)
        worst = eq - notional * (mae + FEE)
        if R["daily"] is not None and worst <= day_start_eq * (1 - R["daily"]): return False
        if R["maxloss"] is not None and worst <= 1 - R["maxloss"]: return False
        if worst <= 0: return False
        pnl = notional * (ret - 2 * FEE)
        eq += pnl; days.add(day); daypnl[day] = daypnl.get(day, 0) + pnl
        if eq >= 1 + R["target"] and len(days) >= R["mindays"]:
            if not R["consist"] or max(daypnl.values()) <= 0.4 * (eq - 1):
                return True
    return False


def run_gambler(P, start_i, hours, R, rg):
    eq = 1.0; days_used = 0; i = start_i; end = start_i + hours
    lev = min(R["lev"], 3.0)
    while i < end - 2:
        day_start = eq
        rooms = []
        if R["daily"] is not None: rooms.append(R["daily"] * day_start)
        if R["maxloss"] is not None: rooms.append(eq - (1 - R["maxloss"]))
        if R["risk"] is not None: rooms.append(R["risk"] * eq)
        remaining = 1 + R["target"] - eq
        goal = remaining if not R["consist"] else min(remaining, 0.35 * R["target"]) + 0.002
        side = 1 if rg.random() < 0.5 else -1
        if rooms:
            room = 0.9 * min(rooms)
            N = lev * eq
            sd = room / N - 2 * FEE
            if sd < 0.002:                       # loss room too small for 3x: shrink size instead
                sd = 0.002; N = room / (sd + 2 * FEE)
            if N <= 0: return False
            td = goal / N + 2 * FEE
            j, ret, mae = walk(P, i, side, sd, td, 24)
            eq += N * (ret - 2 * FEE)
        else:
            N = lev * eq
            j, ret, mae = walk(P, i, side, 1 / lev, remaining / N + 2 * FEE, end - i)
            eq += N * (ret - 2 * FEE)
        if eq <= 0: return False
        if R["maxloss"] is not None and eq <= 1 - R["maxloss"]: return False
        if R["daily"] is not None and eq <= day_start * (1 - R["daily"]): return False
        days_used += 1
        i = (j // 24 + 1) * 24 + (start_i % 24)  # next day
        if eq >= 1 + R["target"]:
            days_left = (end - i) // 24
            return days_used + days_left >= R["mindays"]   # tiny trades fill the remaining trading days
    return False


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rg = np.random.default_rng(11)
    data = load()
    print(f"{len(data)} coins loaded; building trade lists...", flush=True)
    trades = {s: {c: np.array(build_trades(P, s, rg), float).reshape(-1, 6) for c, P in data.items()} for s in STYLES}
    for s in STYLES:
        allr = np.concatenate([t[:, 4] / t[:, 3] for t in trades[s].values() if len(t)])
        print(f"  {s:<10} {len(allr):6d} trades, avg {allr.mean():+.3f}R before fees")
    coins = list(data)
    grid = dict(target=[0.08, 0.10, 0.15, 0.20], daily=[None, 0.03, 0.05], maxloss=[None, 0.06, 0.10],
                risk=[None, 0.01, 0.02], lev=[3.0, 10.0], days=[14, 30], mindays=[0, 5], consist=[False, True])
    keys = list(grid)
    rows = []
    starts = []
    for _ in range(n):
        c = coins[rg.integers(len(coins))]; P = data[c]
        starts.append((c, int(rg.integers(300, len(P["c"]) - 24 * 31))))
    combos = list(itertools.product(*grid.values()))
    print(f"{len(combos)} rule sets x {len(STYLES)+1} styles x {n} attempts\n", flush=True)
    for ci, combo in enumerate(combos):
        R = dict(zip(keys, combo)); hours = R["days"] * 24
        res = {}
        for s in STYLES:
            res[s] = np.mean([run_normal(trades[s][c], i, hours, R) for c, i in starts])
        res["gambler"] = np.mean([run_gambler(data[c], i, hours, R, rg) for c, i in starts])
        rows.append({**R, **res})
        if ci % 200 == 0:
            print(f"  {ci}/{len(combos)}", flush=True)
    df = pd.DataFrame(rows)
    df["normal_avg"] = df[["random", "trend", "meanrev", "breakout"]].mean(axis=1)
    df["worst_case"] = df[STYLES + ["gambler"]].max(axis=1)
    df.to_csv("circus_grid.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    show = keys + ["normal_avg", "supertrend", "gambler", "worst_case"]
    print("\nLOWEST worst-case pass rate (highest pass rate of any style):")
    print(df.sort_values(["worst_case", "normal_avg"]).head(15)[show].to_string(index=False))
    print("\nHIGHEST pass rates, for contrast:")
    print(df.sort_values("worst_case", ascending=False).head(5)[show].to_string(index=False))
    print("\nWhat each rule does to the gambler and to normal traders (average over the grid):")
    for k in keys:
        print(f"  {k}: " + "  ".join(f"{v}: normal {g.normal_avg.mean()*100:4.1f}% gambler {g.gambler.mean()*100:4.1f}%"
                                     for v, g in df.groupby(k, dropna=False)))


if __name__ == "__main__":
    main()
