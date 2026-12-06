#!/usr/bin/env python3
"""
regime_filter.py -- only take trend signals when the market is trending (6 Dec 2026).

Systems (the verified / near-pass ones, unchanged):
  TURTLE    Turtle S2: 55-bar breakout, 20-bar exit, 2N stop (daily)
  STMS      Supertrend(10,3) + structure (swing 10) agree, exit on disagreement (daily)
  STMS12    12h Supertrend + structure, engulfing / swing exit (ms_exits E2)
Regime filters, standard settings, fixed before the run -- a trade is TAKEN only if the filter
says "trending" on its entry bar; exits are untouched (a filter never closes a trade):
  ER     Kaufman Efficiency Ratio(20) > 0.30
  CHOP   Choppiness Index(14) < 50
  ADX    ADX(14) > 25
Also shown: TURTLE longs + STMS shorts (Turtle for up-trends, Supertrend for shorts).
A filter only counts if it beats the SAME system unfiltered in both halves AND its excess over
random timing has t > 2.5 (9 filtered cells). Book, control, null as ms_lab. Top 30 coins, 2023-26.
Leverage note: a filter changes the Sharpe; leverage only scales it.
USAGE  python3 -u regime_filter.py
"""
import math
import numpy as np, pandas as pd
import ms_lab as M, ms_exits as X, hist_test as HT, v29_test as V, turtle as TU, setup_lab as S

_O = [None]


def er(c, n=20):
    ch = np.abs(c - np.r_[np.full(n, np.nan), c[:-n]])
    vol = pd.Series(np.abs(np.diff(c, prepend=np.nan))).rolling(n).sum().to_numpy()
    return ch / vol


def chop(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    s = pd.Series(tr).rolling(n).sum().to_numpy()
    rng = pd.Series(h).rolling(n).max().to_numpy() - pd.Series(l).rolling(n).min().to_numpy()
    return 100 * np.log10(s / rng) / np.log10(n)


def base(system, o, h, l, c):
    if system == "TURTLE":
        return TU.positions(h, l, c, 55, 20)
    if system == "STMS12":
        return X.build("E2", o, h, l, c, 10)
    sdir, _, _ = M.leviathan(h, l, c, 10)
    st = HT.supertrend_dir(h, l, c)
    return np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan)


def gate(pos, ok):
    """keep a trade (a run of one non-zero side) only if `ok` was true on its first bar."""
    out = pos.copy(); keep = False
    for t in range(len(pos)):
        p = pos[t]
        if not np.isfinite(p):
            continue
        prev = pos[t - 1] if t > 0 and np.isfinite(pos[t - 1]) else 0.0
        if p != 0 and p != prev:
            keep = bool(ok[t]) if np.isfinite(ok[t]) else False
        if p != 0 and not keep:
            out[t] = 0.0
    return out


def build(system, filt, o, h, l, c):
    if system == "COMBO":
        tp = base("TURTLE", o, h, l, c); sp = base("STMS", o, h, l, c)
        return np.where(np.nan_to_num(tp) > 0, tp, np.where(np.nan_to_num(sp) < 0, sp, np.where(np.isfinite(tp) & np.isfinite(sp), 0.0, np.nan)))
    p = base(system, o, h, l, c)
    if filt == "none":
        return p
    if filt == "ER":
        ok = er(c) > 0.30
    elif filt == "CHOP":
        ok = chop(h, l, c) < 50
    else:
        ok = V.adx(h, l, c, 14) > 25
    return gate(p, ok.astype(float))


def ev(bars, system, filt, rg):
    M.build = lambda k, h, l, c, n: build(system, filt, _O[0], h, l, c)
    ss, cc, tr = [], [], 0
    for coin, d in bars.items():
        _O[0] = d["open"].to_numpy(float)
        s, c, t = M.evaluate({coin: d}, "x", 10, rg)
        ss.append(s.rename(coin)); cc.append(c.rename(coin)); tr += t
    return pd.concat(ss, axis=1).mean(axis=1), pd.concat(cc, axis=1).mean(axis=1), tr


def main():
    rg = np.random.default_rng(30)
    sr = lambda y: y.mean() / y.std() * math.sqrt(365)
    for system, tf in (("TURTLE", "1d"), ("STMS", "1d"), ("STMS12", "12h")):
        bars = M.load(tf)
        print(f"\n== {system} ({tf}) ==")
        s0, c0, t0 = ev(bars, system, "none", rg)
        M.report(f"{system} unfiltered", s0, c0, t0, tmin=99)
        mid = s0.index[len(s0) // 2]
        for f in ("ER", "CHOP", "ADX"):
            s1, c1, t1 = ev(bars, system, f, rg)
            M.report(f"{system} + {f}", s1, c1, t1, tmin=2.5)
            b1, b2 = sr(s1[s1.index < mid]) - sr(s0[s0.index < mid]), sr(s1[s1.index >= mid]) - sr(s0[s0.index >= mid])
            print(f"      vs unfiltered: Sharpe {sr(s1) - sr(s0):+.2f} (halves {b1:+.2f} / {b2:+.2f})"
                  f"  -> {'better in both halves' if b1 > 0 and b2 > 0 else 'not better in both halves'}")
        if system == "STMS":
            M.report("COMBO Turtle longs + STMS shorts", *ev(bars, "COMBO", "none", rg), tmin=99)
    bars = M.load("1d")
    print("\n== null (random-walk bars, daily): filters should not help ==")
    for seed in (1, 2):
        fake = S.fake_world(bars, seed)
        for f in ("none", "ER", "CHOP"):
            M.report(f"fake{seed} TURTLE {f}", *ev(fake, "TURTLE", f, rg), tmin=99)


if __name__ == "__main__":
    main()
