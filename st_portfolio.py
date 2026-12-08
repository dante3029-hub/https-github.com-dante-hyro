#!/usr/bin/env python3
"""
st_portfolio.py -- Dante's verified 4h Supertrend system as a PORTFOLIO, with safety barriers (8 Dec 2026).

Trades: exactly the verified rules (dante_st_system.py), every coin in the local 1h data (63) or the 25
liquid ones, 2023-26, each trade marked to market at every 4h close (so drawdowns include open trades).
Portfolio variants, fixed before the run:
  A  no barrier              1% risk per trade, take every signal
  B  open-trade cap          at most 6 trades open at once (later signals skipped)
  C  direction cap           at most 4 open longs and 4 open shorts
  D  drawdown sizing         risk per trade = 1% x max(0.25, 1 - drawdown / 30%) at entry
  E  B + D
Reported: average % a week, % of weeks green, worst week, max drawdown, weekly Sharpe, trades/week.
Equity is not compounded (risk is % of starting equity), so weekly % add up.
USAGE  python3 -u st_portfolio.py
"""
import math, os
import numpy as np, pandas as pd
import v29_test as V, dante_st_system as D

SIDE_FEE = 0.00085


def load_all():
    out, raw = {}, {}
    for f in sorted(os.listdir(V.PERP)):
        if not f.endswith("_1h.csv"):
            continue
        coin = f[:-7]
        try:
            k = pd.read_csv(f"{V.PERP}/{f}")
        except Exception as e:
            print("skip", coin, e); continue
        k.index = pd.to_datetime(k.open_time, unit="ms"); k = k.sort_index()
        k = k[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce").dropna()
        k = k[k.index >= D.D0]; raw[coin] = k
        b = k.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        if len(b) > 600:
            out[coin] = b
    return out, raw


def trades_with_paths(bars, raw):
    """every verified-rule trade with its cumulative-R path at each 4h close (fees included)."""
    T = []
    for coin, d in bars.items():
        P = D.prep(d, raw[coin], "4h"); o, h, l, c, tr, tr2 = P["o"], P["h"], P["l"], P["c"], P["tr"], P["tr2"]
        n = len(c); busy = -1; idx = d.index + pd.Timedelta("4h")
        for i in range(21, n - 2):
            if i <= busy or tr[i] == tr[i - 1] or tr[i] == 0 or tr[i - 1] == 0:
                continue
            side = int(tr[i])
            if not (np.isfinite(P["daily"][i]) and P["daily"][i] == side and np.isfinite(P["vavg"][i]) and P["v"][i] > 1.5 * P["vavg"][i]):
                continue
            stop = D.stop_from_line(P, i, side)
            if not np.isfinite(stop):
                continue
            e = o[i + 1]; risk = (e - stop) * side
            if not risk > 0:
                continue
            tp1 = e + side * 1.5 * risk; size = 1.0; real = -SIDE_FEE * e / risk; got = False; ex_next = False
            path_t, path_r = [], []
            j = i + 1
            while j < n:
                if ex_next:
                    real += size * side * (o[j] - e) / risk - size * SIDE_FEE * e / risk; size = 0.0
                    path_t.append(idx[j - 1] + pd.Timedelta("1min")); path_r.append(real); break
                if (l[j] <= stop) if side > 0 else (h[j] >= stop):
                    px = min(stop, o[j]) if side > 0 else max(stop, o[j])
                    real += size * side * (px - e) / risk - size * SIDE_FEE * e / risk; size = 0.0
                    path_t.append(idx[j]); path_r.append(real); break
                if not got and ((h[j] >= tp1) if side > 0 else (l[j] <= tp1)):
                    real += 0.5 * side * (tp1 - e) / risk - 0.5 * SIDE_FEE * e / risk; size = 0.5; got = True
                    stop = max(stop, e) if side > 0 else min(stop, e)
                ns = D.stop_from_line(P, j, side)
                if np.isfinite(ns) and tr[j] == side:
                    stop = max(stop, ns) if side > 0 else min(stop, ns)
                path_t.append(idx[j]); path_r.append(real + size * side * (c[j] - e) / risk)
                if tr[j] == -side or (got and tr2[j] == -side and tr2[j - 1] == side):
                    ex_next = True
                j += 1
            if not path_t:
                continue
            busy = j
            T.append(dict(coin=coin, side=side, entry=idx[i], exit=path_t[-1], final=path_r[-1],
                          path=pd.Series(path_r, index=pd.DatetimeIndex(path_t))))
    return sorted(T, key=lambda x: x["entry"])


def portfolio(T, variant, days):
    """daily equity P&L (fraction of starting equity) under a portfolio rule."""
    pnl = pd.Series(0.0, index=days); taken = 0
    open_tr = []                     # (exit, side)
    eq_track = pd.Series(0.0, index=days)
    realised_by_day = {}
    for t in T:
        now = t["entry"]
        open_tr = [x for x in open_tr if x[0] > now]
        if variant in ("B", "E") and len(open_tr) >= 6:
            continue
        if variant == "C" and sum(1 for x in open_tr if x[1] == t["side"]) >= 4:
            continue
        risk = 0.01
        if variant in ("D", "E"):
            cum = pnl.loc[:now.normalize()].cumsum()
            dd = float((cum - cum.cummax()).iloc[-1]) if len(cum) else 0.0
            risk = 0.01 * max(0.25, 1 + dd / 0.30)
        p = t["path"] * risk
        inc = p.diff().fillna(p.iloc[0])
        daily = inc.groupby(inc.index.normalize()).sum()
        pnl = pnl.add(daily.reindex(days).fillna(0.0), fill_value=0.0)
        open_tr.append((t["exit"], t["side"])); taken += 1
    return pnl, taken


def show(label, pnl, taken, weeks):
    w = pnl.resample("W").sum()
    eq = pnl.cumsum(); dd = float((eq - eq.cummax()).min())
    sh = w.mean() / w.std() * math.sqrt(52) if w.std() > 0 else 0
    print(f"  {label:<26} {taken/weeks:5.1f} trades/wk  avg {w.mean()*100:+.2f}%/wk  green weeks {(w>0).mean()*100:3.0f}%"
          f"  worst week {w.min()*100:+.1f}%  max DD {dd*100:+.1f}%  weekly Sharpe {sh:.2f}  total {eq.iloc[-1]*100:+.0f}%")


def main():
    bars, raw = load_all()
    liquid = [f.split("_oi_")[0] for f in os.listdir("oi_data")]
    T_all = trades_with_paths(bars, raw)
    start = min(t["entry"] for t in T_all).normalize(); end = max(t["exit"] for t in T_all).normalize()
    days = pd.date_range(start, end, freq="1D"); weeks = len(days) / 7
    names = {"A": "no barrier", "B": "max 6 open", "C": "max 4 long / 4 short", "D": "drawdown sizing", "E": "max 6 open + DD sizing"}
    for label, T in ((f"25 liquid coins", [t for t in T_all if t["coin"] in liquid]), (f"all {len(bars)} coins", T_all)):
        print(f"\n== {label}: {len(T)} trades, 1% risk per trade, {days[0].date()} -> {days[-1].date()} ==")
        for v in "ABCDE":
            pnl, n = portfolio(T, v, days)
            show(f"{v} {names[v]}", pnl, n, weeks)


if __name__ == "__main__":
    main()
