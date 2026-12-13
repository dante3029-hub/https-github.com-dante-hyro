#!/usr/bin/env python3
"""
dante_exit_test.py -- exit variants for Dante's verified 4h Supertrend system (13 Dec 2026). Entry unchanged.
Question from Dante: should a CHoCH be the exit instead of the % take-profit (TP1 50% at 1.5R)?
CHoCH (long) = a close below the latest CONFIRMED 3-bar swing low (mirror for shorts) -> exit next open.
  A  as verified: TP1 50% at 1.5R + break-even, rest trails ST(10,2); line stop; exit on main ST flip
  B  no TP1: line stop; exit only on main ST flip (let it all run)
  C  no TP1: fixed initial stop; exit only on CHoCH (pure structure exit)
  D  TP1 50% at 1.5R + break-even, rest exits on CHoCH (instead of the ST(10,2) trail); main ST flip still exits
  E  no TP1: line stop; exit on CHoCH or main ST flip, whichever comes first
Fixed before running. To REPLACE A, a variant must beat A's average R in BOTH halves here, then pass 2019-23.
Same coins, fees (0.085%/side), random control and report as dante_st_system.py. 4h only.
"""
import numpy as np, pandas as pd
import dante_st_system as D

def swings(h, l, k=3):
    n = len(h); sh = np.full(n, np.nan); sl = np.full(n, np.nan); ph, pl = {}, {}; a = b = np.nan
    for i in range(k, n - k):
        if h[i] == h[i - k:i + k + 1].max(): ph.setdefault(i + k, h[i])
        if l[i] == l[i - k:i + k + 1].min(): pl.setdefault(i + k, l[i])
    for t in range(n):
        if t in ph: a = ph[t]
        if t in pl: b = pl[t]
        sh[t], sl[t] = a, b
    return sh, sl

_prep = D.prep
def prep(d, d1h, tf):
    P = _prep(d, d1h, tf); P["sh"], P["sl"] = swings(P["h"], P["l"]); return P
D.prep = prep

def make_sim(tp1_on, line_stop, st_exit, trail2, choch):
    def simulate(P, i, side, stop0):
        o, h, l, c = P["o"], P["h"], P["l"], P["c"]; n = len(c); e_i = i + 1
        if e_i >= n - 1: return None
        e = o[e_i]; risk = (e - stop0) * side
        if not (np.isfinite(e) and risk > 0): return None
        tp1 = e + side * 1.5 * risk; stop = stop0; size = 1.0; pnl = 0.0; fills = 1; got = False; nxt = False
        for j in range(e_i, n):
            if nxt:
                pnl += size * side * (o[j] - e); fills += 1
                return pnl / risk - fills * D.SIDE_FEE * e / risk, j
            hit = (l[j] <= stop) if side > 0 else (h[j] >= stop)
            if hit:
                px = min(stop, o[j]) if side > 0 else max(stop, o[j])
                if j == e_i: px = stop if (side > 0 and o[j] > stop) or (side < 0 and o[j] < stop) else o[j]
                pnl += size * side * (px - e); fills += 1
                return pnl / risk - fills * D.SIDE_FEE * e / risk, j
            if tp1_on and not got and ((h[j] >= tp1) if side > 0 else (l[j] <= tp1)):
                pnl += 0.5 * side * (tp1 - e); size = 0.5; fills += 1; got = True
                stop = max(stop, e) if side > 0 else min(stop, e)
            if line_stop:
                ns = D.stop_from_line(P, j, side)
                if np.isfinite(ns) and P["tr"][j] == side:
                    stop = max(stop, ns) if side > 0 else min(stop, ns)
            if st_exit and P["tr"][j] == -side: nxt = True
            elif trail2 and got and j > 0 and P["tr2"][j] == -side and P["tr2"][j - 1] == side: nxt = True
            elif choch == "always" or (choch == "after_tp1" and got):
                lvl = P["sl"][j - 1] if side > 0 else P["sh"][j - 1]
                if j > e_i and np.isfinite(lvl) and ((c[j] < lvl) if side > 0 else (c[j] > lvl)): nxt = True
        pnl += size * side * (c[n - 1] - e); fills += 1
        return pnl / risk - fills * D.SIDE_FEE * e / risk, n - 1
    return simulate

VARIANTS = {
    "A as verified":           make_sim(True,  True,  True,  True,  None),
    "B no TP1, ST flip only":  make_sim(False, True,  True,  False, None),
    "C no TP1, CHoCH only":    make_sim(False, False, False, False, "always"),
    "D TP1 + CHoCH for rest":  make_sim(True,  True,  True,  False, "after_tp1"),
    "E no TP1, CHoCH or flip": make_sim(False, True,  True,  False, "always"),
}
if __name__ == "__main__":
    bars, raw = D.load("4h")
    print(f"\n== 4h, {len(bars)} coins, 2023-26 ==")
    res = {}
    for name, sim in VARIANTS.items():
        D.simulate = sim
        df = D.report(name, D.run(bars, raw, "4h", np.random.default_rng(2026)))
        if df is not None:
            mid = df.ts.iloc[len(df) // 2]
            res[name] = (df.r[df.ts < mid].mean(), df.r[df.ts >= mid].mean())
    a = res["A as verified"]
    print("\n  avg R by half (vs A):")
    for k, (h1, h2) in res.items():
        better = "beats A in both halves" if (k != "A as verified" and h1 > a[0] and h2 > a[1]) else ""
        print(f"    {k:<24} {h1:+.3f} / {h2:+.3f}  {better}")
