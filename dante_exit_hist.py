#!/usr/bin/env python3
"""
dante_exit_hist.py -- exit variants for Dante's 4h system on Binance 2019-23 (NEVER SEEN). Needs dante_st_hist.py in
the same folder (uses its data download/cache in ~/binance_hist, entries, control and report). Entry unchanged.
  A  as verified: TP1 50% at 1.5R + break-even, rest trails ST(10,2); line stop; exit on main ST flip
  B  no TP1: line stop; exit only on main ST flip
  C  no TP1: fixed initial stop; exit only on CHoCH (close beyond the latest confirmed 3-bar swing against the trade)
  D  TP1 + break-even, rest exits on CHoCH; main ST flip still exits          (info)
  E  no TP1: line stop; exit on CHoCH or main ST flip, whichever first          (info)
PRE-REGISTERED (13 Dec 2026, before this run; B and C were the two that beat A in both halves on 2023-26):
  B or C replaces A only if, on 2019-23: average R beats A in BOTH halves, excess t > 2.0, both excess halves > 0.
USAGE  python3 dante_exit_hist.py            (2019-23 data; reuses the cache from dante_st_hist.py)
       python3 dante_exit_hist.py --selftest (random-walk bars, checks it runs)
"""
import sys
import numpy as np, pandas as pd
import dante_st_hist as D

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

def main():
    if "--selftest" in sys.argv:
        idx = pd.date_range("2019-09-01", "2023-01-31", freq="4h"); base = {}
        for i in range(4):
            g = np.random.default_rng(i)
            base[f"C{i}"] = pd.DataFrame({"close": np.exp(g.normal(0, 0.012, len(idx)).cumsum()) * 100,
                                          "volume": g.lognormal(10, 0.5, len(idx))}, index=idx)
        bars = D.fake_world(base, 1); print("selftest on random-walk bars (expect no edge, no crash)")
    else:
        print("Loading Binance 2019-23 (cached by dante_st_hist.py) ...", flush=True)
        bars = D.load()
    res = {}
    for name, sim in VARIANTS.items():
        D.simulate = sim
        df = D.report(name, D.run(bars, bars, D.TF, np.random.default_rng(2019)))
        if df is not None:
            df = df.assign(x=df.r - df.ctrl)
            m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / m.std(ddof=1) * np.sqrt(len(m))
            mid = df.ts.iloc[len(df) // 2]
            res[name] = dict(h1=df.r[df.ts < mid].mean(), h2=df.r[df.ts >= mid].mean(), t=t,
                             x1=df.x[df.ts < mid].mean(), x2=df.x[df.ts >= mid].mean())
    if "A as verified" in res:
        a = res["A as verified"]
        print("\n  avg R by half, and verdict vs A (pre-registered for B and C):")
        for k, v in res.items():
            verdict = ""
            if k[0] in "BC":
                ok = v["h1"] > a["h1"] and v["h2"] > a["h2"] and v["t"] > 2.0 and v["x1"] > 0 and v["x2"] > 0
                verdict = "REPLACE A" if ok else "keep A"
            print(f"    {k:<24} {v['h1']:+.3f} / {v['h2']:+.3f}   t {v['t']:+.2f}   {verdict}")

if __name__ == "__main__":
    main()
