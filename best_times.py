#!/usr/bin/env python3
"""best_times.py -- PRE-REGISTERED 1 Jan 2027: are there days or hours when the live Supertrend system (4h 0.5% + 8h 0.35% risk, new exit, 25
coins) should not OPEN trades? Open trades are never touched.
 R1  no new trades Thursday + Saturday, UTC days           R2  the same, Melbourne days
 R3  every month, skip the 2 weekdays (UTC) that did worst so far        R4  every month, skip the 2 worst of the six 4-hour entry slots so far
     (R3/R4 learn only from trades already closed, first 365 days learn only)
CONTROL  2,000 shuffles: inside every week the weekday names are dealt out again at random (R4: slot names inside every day).
PASS  skipped trades LOSE on average in both halves, and are worse than the shuffles with p < 0.01 (4 tried). Tables are info."""
import numpy as np, pandas as pd, dante_st_system as D, dante_exit_test as XT
D.simulate = XT.VARIANTS["B no TP1, ST flip only"]; fr = []; N = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
for tf, h, k in (("4h", 4, .5), ("8h", 8, .35)):
    bars, raw = D.load(tf); d = D.run(bars, raw, tf, np.random.default_rng(1), 1); d["inn"] = d.ts + pd.Timedelta(hours=h); d["out"] = d.ts + pd.to_timedelta((d.bars + 1) * h, "h"); d["k"] = k; fr.append(d)
T = pd.concat(fr).sort_values("inn").reset_index(drop=True); r = T.r.to_numpy(); w = r * T.k.to_numpy(); mel = T.inn.dt.tz_localize("UTC").dt.tz_convert("Australia/Melbourne").dt.tz_localize(None); H1 = (T.inn < pd.Timestamp("2025-01-05")).to_numpy()
parts = lambda t: (t.dt.dayofweek.to_numpy(), ((t - pd.Timestamp("2023-01-02")).dt.days // 7).to_numpy())
(ud, uw), (md, mw) = parts(T.inn), parts(mel); slot = (T.inn.dt.hour // 4).to_numpy(); dy = (T.inn.dt.floor("D") - pd.Timestamp("2023-01-02")).dt.days.to_numpy(); mon = pd.date_range(T.inn.min() + pd.Timedelta(days=365), T.inn.max(), freq="MS"); inn, out = T.inn.to_numpy(), T.out.to_numpy()
IDX = [(out < m.to_datetime64(), (inn >= m.to_datetime64()) & (inn < (m + pd.offsets.MonthBegin()).to_datetime64())) for m in mon]
def learn(lab, n):
    s = np.zeros(len(r), bool)
    for tr, te in IDX:
        c = np.bincount(lab[tr], minlength=n); a = np.bincount(lab[tr], r[tr], n) / np.maximum(c, 1); a[c < 10] = 9; s |= te & np.isin(lab, np.argsort(a)[:2])
    return s
def table(lab, names, nm):
    print(f"\n  {nm}"); 
    for i, n in enumerate(names): g = lab == i; print(f"    {n:<12} {g.sum():4d} trades  {r[g].mean():+.3f}R  (2023-24 {r[g & H1].mean():+.3f}, 2025-26 {r[g & ~H1].mean():+.3f})")
table(ud, N, "Entry day, UTC"); table(md, N, "Entry day, Melbourne"); table(slot, [f"{4*i:02d}:00 UTC" for i in range(6)], "Entry time")
rk = [[r[(ud == i) & h].mean() for i in range(7)] for h in (H1, ~H1)]; rs = [[r[(slot == i) & h].mean() for i in range(6)] for h in (H1, ~H1)]; c = lambda q: pd.Series(q[0]).rank().corr(pd.Series(q[1]).rank()); print(f"\n  Do good days stay good? rank match between the halves: weekdays {c(rk):+.2f}, hours {c(rs):+.2f} (1 = same order, 0 = none)")
rg = np.random.default_rng(3); deal = lambda lab, grp, n: np.argsort(rg.random((grp.max() + 2, n)), 1)[grp, lab]; fx = lambda l: np.isin(l, [3, 5]); wins = []; late = inn >= mon[0].to_datetime64(); yrs = lambda m: (T.inn[m].max() - T.inn[m].min()).days / 365
def eq(keep, m): e = pd.Series(np.where(keep & m, w, 0), T.out).sort_index().cumsum(); return w[keep & m].sum() / yrs(m), (e - e.cummax()).min()
print()
for nm, lab, grp, n, f, m in (("R1 no Thu/Sat (UTC)", ud, uw, 7, fx, np.ones(len(r), bool)), ("R2 no Thu/Sat (Melb)", md, mw, 7, fx, np.ones(len(r), bool)), ("R3 learned days", ud, uw, 7, lambda l: learn(l, 7), late), ("R4 learned hours", slot, dy, 6, lambda l: learn(l, 6), late)):
    s = f(lab); ctl = np.array([r[f(deal(lab, grp, n))].mean() for _ in range(2000)]); x = r[s].mean(); p = (1 + (ctl <= x).sum()) / 2001; hh = H1 if m.all() else (np.arange(len(r)) < np.median(np.flatnonzero(late))); a, b = r[s & hh].mean(), r[s & ~hh & m].mean(); y0, d0 = eq(np.ones(len(r), bool), m); y, dd = eq(~s, m); ok = a < 0 and b < 0 and p < .01; wins += [nm] if ok else []
    print(f"  {nm:<21} skips {s.sum():3d} of {m.sum()} trades averaging {x:+.3f}R (halves {a:+.3f} / {b:+.3f}), shuffled {ctl.mean():+.3f}R, p {p:.3f} | account {y0:+.1f} -> {y:+.1f}%/yr, drawdown {d0:.1f} -> {dd:.1f}%  -> {'PASS' if ok else 'REJECT'}")
print("  VERDICT:", ", ".join(wins) or "no day or hour worth avoiding")
