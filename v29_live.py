#!/usr/bin/env python3
"""
v29_live.py -- V29 as Dante says it ran LIVE (6 Dec 2026).

Rules fixed before the run:
  entry   two variants, both 1h, both directions, enter at the NEXT bar's open
            "code"  V29 code signal: Supertrend direction held exactly 5-6 bars,
                    EMA(8) vs EMA(21) agrees, ADX(14) > 18
            "flip"  plain Supertrend flip (no filters)
          per-coin (period, multiplier) from V29's COIN_CONFIGS, default (21, 2.0)
  exit    take profit +1.0%, fixed stop -1.6%, both from the entry price.
          Stop wins if both are touched in the same bar (we can't see inside it).
          No time limit.
  costs   0.17% round trip (0.085% per side)
  book    one trade per coin at a time; signals sorted by entry bar
  control 20 random entry bars per trade, same coin, same side, same exit
  bar     excess over random > 0, monthly-clustered t > 2.4 (several cells),
          both halves positive, average net trade > 0
  null    fake_world() random-walk bars: excess must come out ~0

Break-even arithmetic: a win nets +1.0 - 0.17 = +0.83%, a loss -1.6 - 0.17 = -1.77%,
so the strategy needs to win 1.77 / (0.83 + 1.77) = 68% of trades to break even.

USAGE  python3 -u v29_live.py            (V29 coins, then all coins, then null)
"""
import math, sys
import numpy as np, pandas as pd
import v29_test as V
import setup_lab as S

TP, SL, RT = 0.010, 0.016, 0.0017
V29_COINS = ["ORDI", "STX", "OP", "XRP", "WLD", "ARB", "AVAX", "APT", "ICP", "ENA",
             "PEOPLE", "GALA", "BRETT", "SAND", "ONDO", "LINK", "FIL"]
D0 = pd.Timestamp("2023-01-01")


def fixed_exit(o, h, l, c, i, side):
    """(net return, exit bar) for +1% TP / -1.6% stop from the open of bar i."""
    e = o[i]
    if not (np.isfinite(e) and e > 0):
        return None
    tp, st = e * (1 + side * TP), e * (1 - side * SL)
    for j in range(i, len(c)):
        if side > 0:
            if l[j] <= st:
                px = min(st, o[j]) if j > i else st          # gap through the stop fills at the open
                return px / e - 1 - RT, j
            if h[j] >= tp:
                return TP - RT, j
        else:
            if h[j] >= st:
                px = max(st, o[j]) if j > i else st
                return 1 - px / e - RT, j
            if l[j] <= tp:
                return TP - RT, j
    return side * (c[-1] / e - 1) - RT, len(c) - 1


def signals(coin, d, kind):
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    p, m = V.COIN_CONFIGS.get(coin, (21, 2.0))
    tr, _, _ = V.supertrend(h, l, c, p, m)
    out = []
    if kind == "flip":
        for i in range(p + 3, len(c) - 1):
            if tr[i] != tr[i - 1] and tr[i - 1] != 0:
                out.append((i + 1, int(tr[i])))
        return out
    ef, es, ax = V.ema(c, V.EMA_F), V.ema(c, V.EMA_S), V.adx(h, l, c, V.ADX_P)
    hold = 0
    for i in range(1, len(c) - 1):
        hold = hold + 1 if tr[i] == tr[i - 1] else 1
        if tr[i] == 0 or not (V.CONFIRM <= hold <= V.CONFIRM + 1):
            continue
        side = int(tr[i])
        if (side > 0 and ef[i] <= es[i]) or (side < 0 and ef[i] >= es[i]):
            continue
        if not (np.isfinite(ax[i]) and ax[i] > V.ADX_T):
            continue
        out.append((i + 1, side))
    return out


def run(bars, kind, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n, busy = len(c), -1
        for i, side in sorted(signals(coin, d, kind)):
            if i <= busy or i >= n - 1:
                continue
            res = fixed_exit(o, h, l, c, i, side)
            if res is None:
                continue
            r, busy = res
            ctl = [x[0] for x in (fixed_exit(o, h, l, c, s, side) for s in rg.integers(60, n - 50, n_ctrl)) if x]
            rows.append((coin, d.index[i], side, r, float(np.mean(ctl)), busy - i))
    df = pd.DataFrame(rows, columns=["coin", "ts", "side", "r", "ctrl", "bars"]).sort_values("ts")
    df["x"] = df.r - df.ctrl
    return df


def report(label, df, tmin=2.4):
    if len(df) < 30:
        print(f"  {label:<26} too few trades ({len(df)})"); return
    m = df.groupby(df.ts.dt.to_period("M")).x.mean()
    t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]
    h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > tmin and h1 > 0 and h2 > 0 and df.r.mean() > 0
    days = max((df.ts.max() - df.ts.min()).days, 1)
    print(f"  {label:<26}{len(df):6d} trades ({len(df)/days:4.1f}/day)  win {(df.r>0).mean()*100:3.0f}% (need 68%)"
          f"  avg {df.r.mean()*100:+.3f}%  random {df.ctrl.mean()*100:+.3f}%  excess {df.x.mean()*100:+.3f}%"
          f"  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1*100:+.3f} / {h2*100:+.3f}"
          f"  hold {df.bars.median():.0f}h  {'PASS' if ok else 'REJECT'}")
    return df


def by_side_year(df):
    g = df.groupby([df.ts.dt.year, df.side]).r.agg(["count", "mean", lambda s: (s > 0).mean()])
    g.columns = ["n", "avg", "win"]
    g["avg"] = (g["avg"] * 100).round(3); g["win"] = (g["win"] * 100).round(0)
    print(g.to_string())


def best_quarter(df):
    """Best and worst rolling 90-day stretches of the summed per-trade return --
    shows how a +1% scalper can look brilliant for three months."""
    s = df.set_index("ts").r.resample("D").sum()
    roll = s.rolling(90).sum().dropna()
    print(f"  rolling 90-day sum of trade returns: best {roll.max()*100:+.0f}% (ending {roll.idxmax().date()})"
          f"  worst {roll.min()*100:+.0f}% (ending {roll.idxmin().date()})  share of 90-day windows positive {(roll>0).mean()*100:.0f}%")


def load(coins):
    out = {}
    for coin in coins:
        d = V._load(f"{V.PERP}/{coin}_1h.csv")
        if d is not None and len(d) > 500:
            d = d[d.index >= D0]
            if len(d) > 500:
                out[coin] = d
    return out


def main():
    rg = np.random.default_rng(29)
    v29 = load(V29_COINS)
    print(f"V29 coins with local 1h data: {', '.join(v29)}  ({len(v29)}/{len(V29_COINS)})")
    import os
    every = load(sorted(f[:-7] for f in os.listdir(V.PERP) if f.endswith("_1h.csv")))
    keep = {}
    for kind in ("code", "flip"):
        print(f"\n== entry '{kind}', exit +1% / -1.6% ==")
        keep[kind] = report("V29 coins", run(v29, kind, rg))
        report(f"all {len(every)} coins", run(every, kind, rg))
    for kind in ("code", "flip"):
        if keep[kind] is not None:
            print(f"\n-- '{kind}' on V29 coins, by year and side (avg net %, win %) --")
            by_side_year(keep[kind]); best_quarter(keep[kind])
    print("\n== null: same tests on random-walk bars (excess should be ~0) ==")
    for seed in (1, 2):
        fake = S.fake_world(v29, seed)
        for kind in ("code", "flip"):
            report(f"fake {seed} '{kind}'", run(fake, kind, rg))


if __name__ == "__main__":
    main()
