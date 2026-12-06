#!/usr/bin/env python3
"""
confluence.py -- 1-2 high-conviction trades a week, picked where the proven signals agree (6 Dec 2026).

Signals per coin at each daily close (all from the verified book, no new parameters):
  trend     sign(SMA10 - SMA40)
  ST+MS     Supertrend(10,3) and market structure (swing 10) agree -> +1/-1, else 0
  momentum  21-day return, cross-sectional: top third +1, bottom third -1, else 0
  carry     minus 7-day mean funding, cross-sectional: top third +1 (cheapest to hold long),
            bottom third -1 (richest: short and get paid), else 0; coins with no funding data -> 0
Score = sum (-4..+4). A coin QUALIFIES only if every available signal is non-zero and the same sign
(score +-4, or +-3 when it has no funding data). Strength = |21-day return| / 21-day volatility.

Each week (every 7th day from the start, at the close) take the top N qualifying coins by
strength (N = 1 or 2), long or short as they point; enter at the next day's open.
Exits, fixed before the run:
  week      hold exactly 7 days, exit at the open
  candle    daily engulfing against the trade or a close through the last swing low/high (swing 10),
            exit next open; max 14 days
Fees 0.17% round trip. One trade per coin at a time.
Control: for every pick, 20 random coins from the same universe on the same day, same side, same exit.
Measured: win rate, average net % per trade, average in risk units (return / (daily vol x sqrt(days))),
share of weeks green, excess over random (t clustered by week), halves.
Cells: N 1/2 x 2 exits = 4 -> bar t > 2.3, both halves > 0, average > 0.
Also shown for information: the same picks with score >= 2 only (weaker agreement), to see whether
more agreement really means better odds.
USAGE  python3 -u confluence.py
"""
import math, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import event_audit as EA, short_risk as SR, fvg_revisit as FV, hist_test as HT, funding_sleeve as FS
import ms_lab as M, ms_exits as X

RT = 0.0017
D0 = pd.Timestamp("2023-01-01")


def load():
    bars = {}
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, 1)
        d = d[d.index >= D0].resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if len(d) > 300:
            bars[coin] = d
    idx = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in bars.values()])))
    P = {f: pd.DataFrame({k: v[f] for k, v in bars.items()}).reindex(idx) for f in ("open", "high", "low", "close")}
    return bars, idx, P


def signals(bars, idx, P):
    C = P["close"]
    trend = np.sign(C.rolling(10).mean() - C.rolling(40).mean())
    stms = {}
    for coin, d in bars.items():
        h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
        sdir, _, _ = M.leviathan(h, l, c, 10)
        st = HT.supertrend_dir(h, l, c)
        stms[coin] = pd.Series(np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan), index=d.index)
    stms = pd.DataFrame(stms).reindex(idx)
    ret21 = C / C.shift(21) - 1
    rk = ret21.rank(axis=1, pct=True)
    mom = pd.DataFrame(np.where(rk >= 2 / 3, 1.0, np.where(rk <= 1 / 3, -1.0, 0.0)), index=idx, columns=C.columns).where(rk.notna())
    F = FS.load_funding(idx, list(C.columns))
    has_f = F.abs().rolling(30, min_periods=10).sum() > 0
    f7 = (-F.rolling(7).mean()).where(has_f.reindex(columns=F.columns, fill_value=False))
    frk = f7.rank(axis=1, pct=True)
    carry = pd.DataFrame(np.where(frk >= 2 / 3, 1.0, np.where(frk <= 1 / 3, -1.0, 0.0)), index=idx, columns=f7.columns)
    carry = carry.where(frk.notna()).reindex(columns=C.columns)
    vol21 = np.log(C).diff().rolling(21).std()
    strength = ret21.abs() / (vol21 * math.sqrt(21))
    return trend, stms, mom, carry, strength, vol21


def qualify(trend, stms, mom, carry, t, coin, min_agree):
    vals = [trend.at[t, coin], stms.at[t, coin], mom.at[t, coin]]
    if not all(np.isfinite(v) for v in vals):
        return 0
    cv = carry.at[t, coin] if coin in carry.columns else np.nan
    allv = vals + ([cv] if np.isfinite(cv) else [])
    s = sum(allv)
    if min_agree == "all":
        return int(np.sign(s)) if all(v != 0 and np.sign(v) == np.sign(s) for v in allv) and s != 0 else 0
    return int(np.sign(s)) if abs(s) >= min_agree else 0


def exit_bar(bars, coin, entry_i, side, kind, cache):
    d = bars[coin]; n = len(d)
    if kind == "week":
        return min(entry_i + 7, n - 1)
    if coin not in cache:
        h, l = d.high.to_numpy(float), d.low.to_numpy(float)
        cache[coin] = X.swings(h, l, 10)
    lh, ll = cache[coin]
    o, c = d.open.to_numpy(float), d.close.to_numpy(float)
    for j in range(entry_i, min(entry_i + 14, n - 1)):
        stop = ll[j] if side > 0 else lh[j]
        broke = np.isfinite(stop) and (c[j] < stop if side > 0 else c[j] > stop)
        eng = j > entry_i and ((side > 0 and c[j-1] > o[j-1] and c[j] < o[j] and c[j] < o[j-1]) or
                               (side < 0 and c[j-1] < o[j-1] and c[j] > o[j] and c[j] > o[j-1]))
        if broke or eng:
            return j + 1
    return min(entry_i + 14, n - 1)


def trade(bars, coin, t, side, kind, cache, vol21):
    d = bars[coin]
    if t not in d.index:
        return None
    i = d.index.get_loc(t) + 1                      # next day's open
    if i >= len(d) - 1:
        return None
    x = exit_bar(bars, coin, i, side, kind, cache)
    e, q = d.open.iat[i], d.open.iat[x]
    if not (np.isfinite(e) and np.isfinite(q) and e > 0):
        return None
    r = side * (q / e - 1) - RT
    v = vol21.at[t, coin]
    risk_units = r / (v * math.sqrt(max(x - i, 1))) if np.isfinite(v) and v > 0 else np.nan
    return r, risk_units, x


def run(bars, idx, sig, N, kind, min_agree, rg, n_ctrl=20):
    trend, stms, mom, carry, strength, vol21 = sig
    coins = list(bars); cache = {}; busy = {c: None for c in coins}; rows = []
    week_days = idx[60::7]
    for t in week_days:
        cand = []
        for coin in coins:
            if busy[coin] is not None and busy[coin] > t:
                continue
            s = qualify(trend, stms, mom, carry, t, coin, min_agree)
            st = strength.at[t, coin]
            if s != 0 and np.isfinite(st):
                cand.append((st, coin, s))
        for st, coin, s in sorted(cand, reverse=True)[:N]:
            res = trade(bars, coin, t, s, kind, cache, vol21)
            if res is None:
                continue
            r, ru, x = res
            busy[coin] = bars[coin].index[x]
            ctl = []
            for c2 in rg.choice(coins, n_ctrl):
                cr = trade(bars, c2, t, s, kind, cache, vol21)
                if cr is not None:
                    ctl.append(cr[0])
            rows.append((t, coin, s, r, ru, float(np.mean(ctl)) if ctl else np.nan, x - bars[coin].index.get_loc(t) - 1))
    return pd.DataFrame(rows, columns=["week", "coin", "side", "r", "ru", "ctrl", "days"]).dropna()


def report(label, df, tmin=2.3):
    if len(df) < 20:
        print(f"  {label:<32} too few trades ({len(df)})"); return
    df = df.assign(x=df.r - df.ctrl)
    wk = df.groupby("week").agg(r=("r", "sum"), x=("x", "mean"))
    t = wk.x.mean() / (wk.x.std(ddof=1) / math.sqrt(len(wk)))
    mid = df.week.iloc[len(df) // 2]
    h1, h2 = df.x[df.week < mid].mean(), df.x[df.week >= mid].mean()
    ok = t > tmin and h1 > 0 and h2 > 0 and df.r.mean() > 0
    longs = (df.side > 0).mean()
    print(f"  {label:<32}{len(df):4d} trades ({longs*100:3.0f}% long)  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean()*100:+.2f}%"
          f" ({df.ru.mean():+.2f} risk units)  random {df.ctrl.mean()*100:+.2f}%  excess {df.x.mean()*100:+.2f}%  t {t:+.2f}"
          f"  weeks green {(wk.r>0).mean()*100:3.0f}%  halves {h1*100:+.2f} / {h2*100:+.2f}  hold {df.days.median():.0f}d  {'PASS' if ok else 'REJECT'}")
    return df


def main():
    rg = np.random.default_rng(4)
    bars, idx, P = load()
    sig = signals(bars, idx, P)
    print(f"{len(bars)} coins, daily, {idx[60].date()} -> {idx[-1].date()}; funding data for {sig[3].notna().any().sum()} coins\n")
    print("== all signals agree (pre-registered) ==")
    out = {}
    for kind in ("week", "candle"):
        for N in (1, 2):
            out[(kind, N)] = report(f"top {N}/week, exit {kind}", run(bars, idx, sig, N, kind, "all", rg))
    print("\n== weaker agreement, for comparison (score >= 2) ==")
    for kind in ("week", "candle"):
        report(f"top 2/week, exit {kind}, score>=2", run(bars, idx, sig, 2, kind, 2, rg), tmin=99)
    best = out.get(("week", 2))
    if best is not None:
        print("\n-- top 2/week, 7-day hold: by year and side (avg net %, win %) --")
        g = best.groupby([best.week.dt.year, best.side]).r.agg(["count", "mean", lambda s: (s > 0).mean()])
        g.columns = ["n", "avg%", "win%"]; g["avg%"] = (g["avg%"] * 100).round(2); g["win%"] = (g["win%"] * 100).round(0)
        print(g.to_string())


if __name__ == "__main__":
    main()
