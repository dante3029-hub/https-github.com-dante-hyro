#!/usr/bin/env python3
"""
bnf_brake.py -- BNF stocks with a crash brake. Pre-registered, one run, on the server.

  python3 bnf_brake.py        (needs bnf_stocks.py beside it)

PROBLEM  As an account (10% per position, max 10), BNF lost 52% in 2008-09:
         in a crash every slot fills with falling stocks at once.

VARIANTS (fixed before the first run)
  base   portfolio_sim rules: 10% per position, max 10 open, deepest drops first
  A      HEDGED: each position is paired with an equal-dollar short of SPY
         for exactly the same days, so it earns the stock minus the market.
         The hedge pays the same 0.10% round trip.
  B      200-DAY BRAKE: when SPY's close on the signal day is below its
         200-day average, a new position opens only if fewer than 3 are
         open (else fewer than 10). Positions already held are not closed
         early; they run to their normal exit.
DECISION Adopt the variant with the higher Sharpe over 2005-2026 among those
         whose worst drawdown is better than -30%. If neither qualifies, BNF
         stays out of the live book.
REPORTED per year, volatility, Sharpe, worst drawdown, 2008-09, last 4 years,
         each year, and correlation with SPY.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import bnf_stocks as BS

POS = 0.10
MAX_POS = 10
BRAKE_MAX = 3
DD_LIMIT = -0.30
ENTERED = []           # diagnostics: (entry day, ticker) of every position opened, for audits


def book(data, spy, variant):
    o_spy, c_spy = spy["open"], spy["close"]
    sma200 = c_spy.rolling(200).mean()
    below = (c_spy < sma200)
    sig = []
    for tk, d in data.items():
        c = d.close.values
        sma = pd.Series(c).rolling(BS.SMA).mean().values
        for eb, ex, _ in BS.trades(d, 0.10):
            sig.append((d.index[eb], tk, eb, ex, c[eb - 1] / sma[eb - 1] - 1, d.index[eb - 1]))
    sig.sort(key=lambda x: (x[0], x[4]))
    by_day = {}
    for s in sig:
        by_day.setdefault(s[0], []).append(s)
    days = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in data.values()])))
    open_pos, out = [], []
    ENTERED.clear()
    for day in days:
        for ts, tk, eb, ex, _, sday in by_day.get(day, []):
            cap = MAX_POS
            if variant == "B" and sday in below.index and bool(below.get(sday, False)):
                cap = BRAKE_MAX
            if len(open_pos) < cap:
                ENTERED.append((day, tk))
                open_pos.append({"tk": tk, "eb": eb, "ex": ex, "i": eb})
        r, keep = 0.0, []
        spy_ok = day in c_spy.index
        for p in open_pos:
            d = data[p["tk"]]
            i = p["i"]
            if i >= len(d) or d.index[i] != day:
                keep.append(p)
                continue
            if i == p["eb"]:
                pr = d.close.values[i] / d.open.values[i] - 1 - BS.ROUND_TRIP
                hr = (c_spy[day] / o_spy[day] - 1) if spy_ok else 0.0
                if variant == "A":
                    hr += BS.ROUND_TRIP
            else:
                pr = d.close.values[i] / d.close.values[i - 1] - 1
                prev = c_spy.index[c_spy.index.get_loc(day) - 1] if spy_ok and c_spy.index.get_loc(day) > 0 else None
                hr = (c_spy[day] / c_spy[prev] - 1) if prev is not None else 0.0
            r += POS * (pr - (hr if variant == "A" else 0.0))
            p["i"] = i + 1
            if i < p["ex"]:
                keep.append(p)
        open_pos = keep
        out.append(r)
    return pd.Series(out, index=days)


def stats(r):
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return (eq.iloc[-1] ** (1 / yrs) - 1, r.std() * math.sqrt(252),
            r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else 0.0, (eq / eq.cummax() - 1).min())


def main() -> int:
    data = BS.load(BS.TICKERS)
    spy = BS.load(["SPY"]).get("SPY")
    if spy is None:
        print("  could not load SPY")
        return 1
    spy_r = spy["close"].pct_change()
    print(f"\n  BNF crash brake -- {len(data)} stocks, pre-registered\n")
    print(f"  {'variant':<26}{'per yr':>8}{'vol':>8}{'Sharpe':>8}{'worst DD':>10}{'2008-09':>9}{'last 4y':>9}{'corr SPY':>10}")
    res = {}
    for v, lab in (("base", "base (no brake)"), ("A", "A  hedged with short SPY"), ("B", "B  200-day brake (max 3)")):
        r = book(data, spy, v)
        r = r[r.index >= r.index[30]]
        cg, vol, sh, dd = stats(r)
        crash = (1 + r[(r.index >= "2008-01-01") & (r.index < "2010-01-01")]).prod() - 1
        last = r[r.index >= r.index[-1] - pd.Timedelta(days=4 * 365)]
        corr = r.corr(spy_r.reindex(r.index))
        res[v] = (sh, dd)
        print(f"  {lab:<26}{cg*100:>7.1f}%{vol*100:>7.1f}%{sh:>8.2f}{dd*100:>9.1f}%{crash*100:>8.1f}%"
              f"{stats(last)[2]:>9.2f}{corr:>10.2f}")
        yr = (1 + r).groupby(r.index.year).prod() - 1
        print("      " + "  ".join(f"{y}:{x*100:+.0f}%" for y, x in yr.items()))
    ok = {v: res[v] for v in ("A", "B") if res[v][1] > DD_LIMIT}
    if ok:
        best = max(ok, key=lambda v: ok[v][0])
        print(f"\n  DECISION: variant {best} (Sharpe {res[best][0]:.2f}, worst DD {res[best][1]*100:.1f}%)")
    else:
        print(f"\n  DECISION: neither variant keeps the worst drawdown above {DD_LIMIT*100:.0f}%: BNF stays out of the live book")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
