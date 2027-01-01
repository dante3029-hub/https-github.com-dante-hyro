#!/usr/bin/env python3
"""tight_stop.py -- PRE-REGISTERED 1 Jan 2027: would a TIGHTER starting stop help the live Supertrend system (4h + 8h, new exit, 25 coins)?
Same signals, same trailing Supertrend stop and flip exit. Only the STARTING stop moves: placed at F x the normal distance from entry; the
trailing line takes over once it is closer. Risk per trade stays the same % of the account, so a tighter stop = a bigger position = more fees in R.
F = 0.25, 0.5, 0.75 and BE (normal stop, moved to entry once the trade is 1R up) are the 4 variants; F = 1.25, 1.5 (wider) are info.
BAR  total R a month beats the live system: t > 2.5, in both halves (split 2025-01-05), on 4h AND on 8h."""
import numpy as np, pandas as pd, dante_st_system as D
SPLIT = pd.Timestamp("2025-01-05")
def make(F, be=False):
    def sim(P, i, side, stop0):
        o, h, l, c, tr = (P[k] for k in ("o", "h", "l", "c", "tr")); n = len(c); f = i + 1
        if f >= n - 1: return None
        e = o[f]; full = (e - stop0) * side
        if not (np.isfinite(e) and full > 0): return None
        risk = F * full; stop = e - side * risk; nxt = False; fee = 2 * D.SIDE_FEE * e / risk
        for j in range(f, n):
            if nxt: return side * (o[j] - e) / risk - fee, j
            if (l[j] <= stop) if side > 0 else (h[j] >= stop):
                px = stop if j == f else (min(stop, o[j]) if side > 0 else max(stop, o[j])); return side * (px - e) / risk - fee, j
            if be and ((h[j] - e) if side > 0 else (e - l[j])) >= risk: stop = max(stop, e) if side > 0 else min(stop, e)
            ns = D.stop_from_line(P, j, side)
            if np.isfinite(ns) and tr[j] == side: stop = max(stop, ns) if side > 0 else min(stop, ns)
            nxt = tr[j] == -side
        return side * (c[n - 1] - e) / risk - fee, n - 1
    return sim
if __name__ == "__main__":
    good = {}
    for tf in ("4h", "8h"):
        bars, raw = D.load(tf); base = None; print(f"\n== {tf} ==")
        for nm, F, be in (("live (1.00x)", 1, 0), ("0.75x", .75, 0), ("0.50x", .5, 0), ("0.25x", .25, 0), ("BE at +1R", 1, 1), ("1.25x (info)", 1.25, 0), ("1.50x (info)", 1.5, 0)):
            D.simulate = make(F, be); d = D.run(bars, raw, tf, np.random.default_rng(1), 1); ds = d.groupby(d.ts.dt.floor("D")).r.sum(); m = ds.resample("MS").sum(); base = m if base is None else base; x = m.reindex(base.index).fillna(0) - base; h = x.index < SPLIT
            eq = ds.cumsum(); dd = (eq - eq.cummax()).min(); t = x.mean() / (x.std() / len(x) ** .5) if x.std() > 0 else 0; a, b = x[h].sum(), x[~h].sum(); streak = mx = 0
            for r in d.r: streak = streak + 1 if r <= 0 else 0; mx = max(mx, streak)
            print(f"  {nm:<13} stop {d.pct.median()*F*100:4.1f}%  {len(d):4d} trades  win {100*(d.r>0).mean():2.0f}%  avg {d.r.mean():+.3f}R  total {d.r.sum():+5.0f}R  worst drawdown {dd:4.0f}R  longest losing run {mx}  | vs live {a:+.0f} / {b:+.0f}R, t {t:+.2f}", flush=True)
            if "info" not in nm and "live" not in nm: good.setdefault(nm, []).append(t > 2.5 and a > 0 and b > 0)
    print("\n  VERDICT:", ", ".join(k for k, v in good.items() if all(v)) or "no tighter stop beats the live one")
