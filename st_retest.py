#!/usr/bin/env python3
"""
st_retest.py -- enter on the RETEST of the Supertrend line, not the flip (6 Dec 2026).

Setup: Supertrend(10,3) and structure (swing 10) agree (same as the 12h near pass). The Supertrend
line here is the trailing band (lower band in an up-trend, upper in a down-trend), computed with
the same function that gives the direction, so line and direction always match.
Entries, fixed before the run:
  A flip        enter at the close of the bar the setup starts                      (baseline)
  B retest-1    first bar in the setup whose low comes within 1 ATR(10) of the line (high, for
                shorts) AND closes in the trend direction (green and above the line for longs);
                enter at that close. One entry per setup.
  C retest-all  as B, but re-enter on every later retest while the setup holds
Exits for all: the engulfing / swing exit (ms_exits E2) OR a close beyond the line minus 0.25 ATR
("stop just past the line"), OR the setup ending.
Note: stops are checked on closes (the engine holds positions close to close), so a wick through
the line does not stop the trade here; live, an intrabar stop would sometimes exit earlier.
Cells: B, C on 12h and daily = 4 -> bar t > 2.4 AND better than A in both halves.
USAGE  python3 -u st_retest.py
"""
import math
import numpy as np, pandas as pd
import ms_lab as M, ms_exits as X, v29_test as V, setup_lab as S

_O = [None]


def build(kind, o, h, l, c):
    tr, fu, fl = V.supertrend(h, l, c, 10, 3.0)
    sdir, _, _ = M.leviathan(h, l, c, 10)
    st = np.where(tr == 0, np.nan, tr.astype(float))
    agree = np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan)
    A = V.atr(h, l, c, 10)
    lh, ll = X.swings(h, l, 10)
    T = len(c); pos = np.full(T, np.nan); cur = 0.0; side = 0.0; used = True
    for t in range(1, T):
        a = agree[t]
        if not np.isfinite(a) or not np.isfinite(A[t]):
            continue
        new_setup = a != 0 and (not np.isfinite(agree[t - 1]) or a != agree[t - 1])
        if new_setup:
            side, used = a, False
        elif a == 0:
            side, used = 0.0, True
        line = fl[t] if side > 0 else fu[t]
        # exits
        if cur != 0:
            ln = fl[t] if cur > 0 else fu[t]
            past_line = np.isfinite(ln) and (c[t] < ln - 0.25 * A[t] if cur > 0 else c[t] > ln + 0.25 * A[t])
            stop = ll[t] if cur > 0 else lh[t]
            broke = np.isfinite(stop) and (c[t] < stop if cur > 0 else c[t] > stop)
            eng = (cur > 0 and c[t-1] > o[t-1] and c[t] < o[t] and c[t] < o[t-1]) or \
                  (cur < 0 and c[t-1] < o[t-1] and c[t] > o[t] and c[t] > o[t-1])
            if past_line or broke or eng or a != cur:
                cur = 0.0
        # entries
        if cur == 0 and side != 0 and (not used or kind == "C") and np.isfinite(line):
            if kind == "A":
                go = new_setup
            else:
                near = (l[t] <= line + A[t]) if side > 0 else (h[t] >= line - A[t])
                close_ok = (c[t] > o[t] and c[t] > line) if side > 0 else (c[t] < o[t] and c[t] < line)
                go = near and close_ok and not new_setup
            if go:
                cur, used = side, True
        pos[t] = cur
    return pos


def ev(bars, kind, rg):
    M.build = lambda k, h, l, c, n: build(kind, _O[0], h, l, c)
    ss, cc, tr = [], [], 0
    for coin, d in bars.items():
        _O[0] = d["open"].to_numpy(float)
        s, c, t = M.evaluate({coin: d}, "x", 10, rg)
        ss.append(s.rename(coin)); cc.append(c.rename(coin)); tr += t
    return pd.concat(ss, axis=1).mean(axis=1), pd.concat(cc, axis=1).mean(axis=1), tr


def main():
    rg = np.random.default_rng(77)
    sr = lambda y: y.mean() / y.std() * math.sqrt(365)
    names = {"A": "flip (baseline)", "B": "first retest", "C": "every retest"}
    for tf in ("12h", "1d"):
        bars = M.load(tf)
        print(f"\n== {tf} ==")
        res = {}
        for k in ("A", "B", "C"):
            res[k] = ev(bars, k, rg)
            M.report(f"{k} {names[k]}", *res[k], tmin=99 if k == "A" else 2.4)
        s0 = res["A"][0]; mid = s0.index[len(s0) // 2]
        for k in ("B", "C"):
            s1 = res[k][0]
            b1 = sr(s1[s1.index < mid]) - sr(s0[s0.index < mid]); b2 = sr(s1[s1.index >= mid]) - sr(s0[s0.index >= mid])
            print(f"      {k} vs flip: Sharpe {sr(s1) - sr(s0):+.2f} (halves {b1:+.2f} / {b2:+.2f})")
        if tf == "12h":
            for seed in (1, 2):
                fake = S.fake_world(bars, seed)
                for k in ("A", "B"):
                    M.report(f"fake{seed} {k}", *ev(fake, k, rg), tmin=99)


if __name__ == "__main__":
    main()
