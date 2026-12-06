#!/usr/bin/env python3
"""
st_wide_4h.py -- Supertrend ATR 10 x multiplier 10 on 4h, long and short (6 Dec 2026).

Rules fixed before the run:
  signal   Supertrend(ATR 10, mult 10) on 4h bars (resampled from 1h).
  trade    always in: long while the trend is up, short while down; flip at the
           next 4h open after a close through the line (the line is the stop).
  costs    0.17% round trip per flip (0.085% per side), charged on each change.
  book     equal weight across coins, daily P&L.
  control  same position series circularly shifted by a random offset (20 draws per
           coin): same time long/short and same number of flips, wrong timing.
  bar      excess t > 2.4 (monthly-clustered), both halves positive, Sharpe > 0.
  null     fake_world() random-walk bars: excess should be ~0.
  neighbours  (7,10) (14,10) (10,8) (10,12) reported to check it isn't a lucky setting.

USAGE  python3 -u st_wide_4h.py
"""
import math, os
import numpy as np, pandas as pd
import v29_test as V
import setup_lab as S

RT = 0.0017
D0 = pd.Timestamp("2023-01-01")
V29 = ["ORDI", "STX", "OP", "XRP", "WLD", "ARB", "AVAX", "APT", "ONDO", "LINK", "FIL"]


def load(coins):
    out = {}
    for c in coins:
        d = V._load(f"{V.PERP}/{c}_1h.csv")
        if d is None:
            continue
        d = d[d.index >= D0].resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if len(d) > 600:
            out[c] = d
    return out


def positions(d, p, m):
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    tr, _, _ = V.supertrend(h, l, c, p, m)
    pos = pd.Series(tr.astype(float), index=d.index).replace(0, np.nan)
    return pos.shift(1)           # known at the close of bar t-1, held through bar t (open-to-open approx via close-to-close)


def pnl(d, pos):
    r = d.close.pct_change()
    p = pos.fillna(0)
    return p * r - p.diff().abs().fillna(0) * RT / 2


def run(bars, p, m, rg, n_ctrl=20):
    sig, ctl = {}, {}
    for coin, d in bars.items():
        pos = positions(d, p, m)
        sig[coin] = pnl(d, pos)
        valid = pos.dropna()
        draws = []
        for k in rg.integers(len(valid) // 10, len(valid) - len(valid) // 10, n_ctrl):
            sh = pd.Series(np.roll(valid.to_numpy(), k), index=valid.index).reindex(d.index)
            draws.append(pnl(d, sh))
        ctl[coin] = pd.concat(draws, axis=1).mean(axis=1)
    s = pd.DataFrame(sig).resample("D").sum().mean(axis=1)
    c = pd.DataFrame(ctl).resample("D").sum().mean(axis=1)
    flips = np.mean([positions(d, p, m).diff().abs().gt(0).sum() / (len(d) / 6 / 365) for d in bars.values()])
    return s, c, flips


def report(label, s, c, flips, tmin=2.4):
    x = s - c
    mo = x.groupby(x.index.to_period("M")).sum()
    t = mo.mean() / (mo.std(ddof=1) / math.sqrt(len(mo)))
    sh = s.mean() / s.std() * math.sqrt(365)
    shc = c.mean() / c.std() * math.sqrt(365)
    mid = len(x) // 2
    h1 = x.iloc[:mid].mean() * 365 / (s.std() * math.sqrt(365))
    h2 = x.iloc[mid:].mean() * 365 / (s.std() * math.sqrt(365))
    eq = (1 + s / s.std() * 0.15 / math.sqrt(365)).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    ok = t > tmin and h1 > 0 and h2 > 0 and sh > 0
    print(f"  {label:<24} Sharpe {sh:+.2f} (random timing {shc:+.2f})  excess t {t:+.2f} ({int((mo>0).sum())}/{len(mo)} months)"
          f"  halves {h1:+.2f} / {h2:+.2f}  flips/coin/yr {flips:4.0f}  worst DD at 15% vol {dd*100:.0f}%  {'PASS' if ok else 'REJECT'}")


def main():
    rg = np.random.default_rng(1010)
    v29 = load(V29)
    every = load(sorted(f[:-7] for f in os.listdir(V.PERP) if f.endswith("_1h.csv")))
    print(f"4h bars from 2023, {len(v29)} V29 coins, {len(every)} coins total\n")
    print("== Supertrend 10 / 10, 4h, always in ==")
    report("V29 coins", *run(v29, 10, 10, rg))
    report(f"all {len(every)} coins", *run(every, 10, 10, rg))
    print("\n== neighbours (all coins) ==")
    for p, m in ((7, 10), (14, 10), (10, 8), (10, 12), (10, 3)):
        report(f"ST {p}/{m}", *run(every, p, m, rg))
    print("\n== null: random-walk bars ==")
    for seed in (1, 2):
        report(f"fake {seed}", *run(S.fake_world(every, seed), 10, 10, rg))


if __name__ == "__main__":
    main()
