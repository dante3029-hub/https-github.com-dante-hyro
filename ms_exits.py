#!/usr/bin/env python3
"""
ms_exits.py -- exits for the 12h Supertrend + structure entry (6 Dec 2026).

Entry (same as ms_lab ST+MS, swing 10, 12h): a position opens when Supertrend(10,3) and the
Leviathan structure direction START agreeing (fresh agreement only, no re-entry inside one).
Exits, fixed before the run -- whichever fires first; Supertrend/structure disagreement is NOT
used except in E0 and E4:
  E0 base       exit when Supertrend or structure disagrees (what ms_lab tested)
  E1 swing      exit on a close below the last confirmed swing low (long) / above the last swing
                high (short) -- a structure trailing stop
  E2 candle     exit on a 24/7 engulfing against the trade (prior candle with the trade, this one
                against it closing beyond the prior open)
                or a close below the last swing low
  E3 chandelier 3 x ATR14 below the highest close since entry (long), never loosened
  E4 BOS only   exit only when structure flips (opposite BOS), ignore Supertrend
  E5 scale      half off at +2 ATR, rest on the swing-low trail (E1)
Book, control, bar and null as ms_lab (vol-sized, 0.085%/side, circular-shift control,
t > 2.6 for 6 cells, both halves positive). Null: random-walk bars, same 6 exits.

USAGE  python3 -u ms_exits.py [12h|1d|4h]
"""
import sys, numpy as np
import ms_lab as M, hist_test as HT, setup_lab as S


def swings(h, l, n):
    """last confirmed pivot high / low known at each bar (Leviathan pivots)."""
    T = len(h); lh = np.full(T, np.nan); ll = np.full(T, np.nan); a = b = np.nan
    for t in range(2 * n, T):
        k = t - n
        if h[k] > h[k - n:k].max() and h[k] >= h[k + 1:t + 1].max(): a = h[k]
        if l[k] < l[k - n:k].min() and l[k] <= l[k + 1:t + 1].min(): b = l[k]
        lh[t], ll[t] = a, b
    return lh, ll


def build(exit_kind, o, h, l, c, n=10):
    sdir, _, _ = M.leviathan(h, l, c, n)
    st = HT.supertrend_dir(h, l, c).astype(float)
    agree = np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan)
    lh, ll = swings(h, l, n)
    A = S.atr14(h, l, c)
    pos = np.full(len(c), np.nan); cur = 0.0; size = 1.0; best = ent = np.nan; trail = np.nan
    for t in range(1, len(c)):
        if not np.isfinite(agree[t]):
            continue
        if cur != 0:
            side = cur; out = False
            swing_stop = ll[t] if side > 0 else lh[t]
            broke_swing = np.isfinite(swing_stop) and (c[t] < swing_stop if side > 0 else c[t] > swing_stop)
            if exit_kind == "E0":
                out = agree[t] != side
            elif exit_kind == "E1":
                out = broke_swing
            elif exit_kind == "E2":
                # 24/7 crypto engulfing (no open gap needed): previous candle with the trade,
                # this candle against it and closing beyond the previous candle's open
                engulf = (side > 0 and c[t - 1] > o[t - 1] and c[t] < o[t] and c[t] < o[t - 1]) or \
                         (side < 0 and c[t - 1] < o[t - 1] and c[t] > o[t] and c[t] > o[t - 1])
                out = engulf or broke_swing
            elif exit_kind == "E3":
                best = max(best, c[t]) if side > 0 else min(best, c[t])
                if np.isfinite(A[t]):
                    cand = best - side * 3 * A[t]
                    trail = cand if not np.isfinite(trail) else (max(trail, cand) if side > 0 else min(trail, cand))
                out = np.isfinite(trail) and (c[t] < trail if side > 0 else c[t] > trail)
            elif exit_kind == "E4":
                out = np.isfinite(sdir[t]) and sdir[t] != side
            elif exit_kind == "E5":
                if size == 1.0 and np.isfinite(A[t]) and (c[t] - ent) * side >= 2 * A[t]:
                    size = 0.5
                out = broke_swing
            if out:
                cur = 0.0
        fresh = agree[t] != 0 and agree[t] != agree[t - 1] if np.isfinite(agree[t - 1]) else False
        if cur == 0 and fresh:
            cur = agree[t]; size = 1.0; best = ent = c[t]; trail = np.nan
        pos[t] = cur * size
    return pos


def evaluate(bars, kind, rg):
    orig = M.build
    M.build = lambda k, h, l, c, n: build(kind, _o[0], h, l, c, n)
    try:
        sig, ctl, trades = {}, {}, 0
        out = {}
        for coin, d in bars.items():
            _o[0] = d["open"].to_numpy(float)
            out[coin] = d
        # reuse ms_lab.evaluate coin by coin (it calls M.build); open prices supplied via _o
        import pandas as pd
        sigs, ctls, tr = [], [], 0
        for coin, d in out.items():
            _o[0] = d["open"].to_numpy(float)
            s, c, t = M.evaluate({coin: d}, kind, 10, rg)
            sigs.append(s.rename(coin)); ctls.append(c.rename(coin)); tr += t
        s = pd.concat(sigs, axis=1).mean(axis=1); c = pd.concat(ctls, axis=1).mean(axis=1)
        return s, c, tr
    finally:
        M.build = orig


_o = [None]


def main():
    tf = sys.argv[1] if len(sys.argv) > 1 else "12h"
    rg = np.random.default_rng(12)
    bars = M.load(tf)
    names = {"E0": "base (ST/MS disagree)", "E1": "swing-low trail", "E2": "engulfing or swing",
             "E3": "3 ATR chandelier", "E4": "opposite BOS only", "E5": "half at 2 ATR + swing"}
    print(f"== {tf}, Supertrend + structure swing 10 entry, {len(bars)} coins, 2023-26 ==")
    for k, nm in names.items():
        M.report(f"{k} {nm}", *evaluate(bars, k, rg))
    print("\n== null: random-walk bars ==")
    for seed in (1, 2):
        fake = S.fake_world(bars, seed)
        for k in names:
            M.report(f"fake{seed} {k}", *evaluate(fake, k, rg))


if __name__ == "__main__":
    main()
