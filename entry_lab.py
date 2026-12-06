#!/usr/bin/env python3
"""
entry_lab.py -- entries after the Supertrend buy/sell, all with the engulfing exit (6 Dec 2026).

Setup: Supertrend(10,3) and Leviathan structure (swing 10) agree -> trend side. A setup starts when
that agreement starts and lasts while it holds. Exit for EVERY variant = ms_exits E2: engulfing
candle against the trade, or a close through the last confirmed swing low/high, or the agreement
ending (so no trade outlives its setup). Variants fixed before the run:
  A base     enter on the bar the agreement starts                            (= ms_exits E2 + setup end)
  B 5-bar    enter only once the agreement has held 5 bars (old V29 confirmation)
  C EMA      enter on the first bar of the setup where EMA9 is above EMA21 (below for shorts)
  D fib      impulse = from the last swing low before the setup (long) to the highest high since;
             enter when a bar trades into the 0.618-0.786 retracement and CLOSES as a bullish
             candle (green and closing above the prior candle's high); setup void if price closes
             beyond the impulse start
  E candle   enter on the first 24/7 bullish engulfing (prior red, this green closing above the
             prior open) inside the setup
  F fib+EMA  D, and EMA9 above EMA21 at entry
Only one trade per setup. Shorts mirrored. Timeframes 12h and daily: 12 cells, bar t > 2.6, both
excess halves > 0. Book, control, null as ms_lab.
USAGE  python3 -u entry_lab.py
"""
import numpy as np
import ms_lab as M, ms_exits as X, hist_test as HT, v29_test as V, setup_lab as S

_O = [None]


def build(kind, o, h, l, c, n=10):
    sdir, _, _ = M.leviathan(h, l, c, n)
    st = HT.supertrend_dir(h, l, c).astype(float)
    agree = np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan)
    lh, ll = X.swings(h, l, n)
    e9, e21 = V.ema(c, 9), V.ema(c, 21)
    T = len(c); pos = np.full(T, np.nan)
    cur = 0.0; side = 0.0; age = 0; used = True; anchor = peak = np.nan
    for t in range(1, T):
        if not np.isfinite(agree[t]):
            continue
        a = agree[t]
        # setup bookkeeping
        if a != 0 and (not np.isfinite(agree[t - 1]) or a != agree[t - 1]):
            side, age, used = a, 0, False
            anchor = ll[t] if side > 0 else lh[t]
            peak = h[t] if side > 0 else l[t]
        elif a == 0:
            side, used = 0.0, True
        else:
            age += 1
            peak = max(peak, h[t]) if side > 0 else min(peak, l[t])
        # exit
        if cur != 0:
            stop = ll[t] if cur > 0 else lh[t]
            broke = np.isfinite(stop) and (c[t] < stop if cur > 0 else c[t] > stop)
            engulf = (cur > 0 and c[t-1] > o[t-1] and c[t] < o[t] and c[t] < o[t-1]) or \
                     (cur < 0 and c[t-1] < o[t-1] and c[t] > o[t] and c[t] > o[t-1])
            if broke or engulf or a != cur:
                cur = 0.0
        # entry
        if cur == 0 and side != 0 and not used:
            ema_ok = (e9[t] > e21[t]) if side > 0 else (e9[t] < e21[t])
            go = False
            if kind == "A":
                go = age == 0
            elif kind == "B":
                go = age == 4
            elif kind == "C":
                go = ema_ok
            elif kind == "E":
                go = (side > 0 and c[t-1] < o[t-1] and c[t] > o[t] and c[t] > o[t-1]) or \
                     (side < 0 and c[t-1] > o[t-1] and c[t] < o[t] and c[t] < o[t-1])
            elif kind in ("D", "F") and np.isfinite(anchor):
                rng = (peak - anchor) * side
                if rng > 0:
                    if (c[t] - anchor) * side < 0:
                        used = True                      # impulse start broken: setup void
                    else:
                        z1 = peak - side * 0.618 * rng; z2 = peak - side * 0.786 * rng
                        touched = (l[t] <= z1 and h[t] >= z2) if side > 0 else (h[t] >= z1 and l[t] <= z2)
                        candle = (c[t] > o[t] and c[t] > h[t-1]) if side > 0 else (c[t] < o[t] and c[t] < l[t-1])
                        go = touched and candle and (ema_ok if kind == "F" else True)
            if go:
                cur, used = side, True
        pos[t] = cur
    return pos


def main():
    rg = np.random.default_rng(618)
    names = {"A": "base (enter at flip)", "B": "5-bar confirmation", "C": "EMA 9/21 agrees",
             "D": "fib 0.618-0.786 + candle", "E": "bullish engulfing", "F": "fib + candle + EMA"}
    M.build = lambda k, h, l, c, n: build(k, _O[0], h, l, c, n)
    def ev(bars, k):
        import pandas as pd
        ss, cc, tr = [], [], 0
        for coin, d in bars.items():
            _O[0] = d["open"].to_numpy(float)
            s, c, t = M.evaluate({coin: d}, k, 10, rg)
            ss.append(s.rename(coin)); cc.append(c.rename(coin)); tr += t
        return pd.concat(ss, axis=1).mean(axis=1), pd.concat(cc, axis=1).mean(axis=1), tr
    for tf in ("12h", "1d"):
        bars = M.load(tf)
        print(f"\n== {tf}, Supertrend + structure setup, engulfing / swing exit ==")
        for k, nm in names.items():
            M.report(f"{k} {nm}", *ev(bars, k))
        if tf == "12h":
            print("  -- null (random-walk bars) --")
            for seed in (1, 2):
                fake = S.fake_world(bars, seed)
                for k in ("A", "D", "E"):
                    M.report(f"fake{seed} {k}", *ev(fake, k))


if __name__ == "__main__":
    main()
