#!/usr/bin/env python3
"""pause_switch.py -- PRE-REGISTERED 1 Jan 2027: can a switch tell us when to STOP taking new trades on the live Supertrend system?
4h + 8h together (0.5% / 0.35% risk), new exit, 25 coins. Open trades are left alone; the system keeps being tracked on paper while
paused, so a switch can turn back on. Each switch is set once a day at 00:00 UTC from trades already CLOSED or prices already known.
 P1 cold     last 10 closed trades add up to less than 0R             P2 streak   7-day break after 5 closed losses in a row
 P3 equity   closed-trade total is below its own average of the last 30 trades
 P4 chop     market barely trending: 20-day efficiency of the average coin < 0.20
 P5 quiet    market's 20-day volatility below its median of the past year (min 120 days)
CONTROL  the same pauses slid to random dates (2,000 shifts).
PASS  skipped trades LOSE on average in both halves (split 2025-01-05), and are worse than random pauses with p < 0.01 (5 tried).
Also: after a loss, is the next trade more likely to lose? (info)"""
import numpy as np, pandas as pd, dante_st_system as D, dante_exit_test as XT
D.simulate = XT.VARIANTS["B no TP1, ST flip only"]; SPLIT = pd.Timestamp("2025-01-05"); fr = []; C = {}
for tf, h, k in (("4h", 4, .5), ("8h", 8, .35)):
    bars, raw = D.load(tf); d = D.run(bars, raw, tf, np.random.default_rng(1), 1); d["inn"] = d.ts + pd.Timedelta(hours=h); d["out"] = d.ts + pd.to_timedelta((d.bars + 1) * h, "h"); d["k"] = k; fr.append(d)
T = pd.concat(fr).sort_values("inn").reset_index(drop=True); Z = T.sort_values("out"); zo, zr = Z.out.to_numpy(), Z.r.to_numpy()
days = pd.date_range(T.inn.min().floor("D"), T.inn.max().ceil("D")); L = np.log(pd.DataFrame({c: d.close.resample("1D").last() for c, d in raw.items()})).diff(); mk = L.mean(axis=1).shift(1)      # value at 00:00 of day d = closes up to d-1
n = np.searchsorted(zo, days.to_numpy(), side="right"); cum = np.r_[0, np.cumsum(zr)]; streak = np.zeros(len(days), bool); run = 0; hit = []
for o, r in zip(zo, zr):
    run = run + 1 if r <= 0 else 0
    if run == 5: hit.append(pd.Timestamp(o)); run = 0
for o in hit: streak |= (days >= o) & (days < o + pd.Timedelta("8D"))
p = mk.cumsum(); eff = (p.diff(20).abs() / mk.abs().rolling(20).sum()).reindex(days); vol = mk.rolling(20).std(); q = (vol < vol.rolling(365, min_periods=120).median()).reindex(days)
M = dict(P1_cold=np.array([i >= 10 and cum[i] - cum[i - 10] < 0 for i in n]), P2_streak=streak, P3_equity=np.array([i >= 30 and cum[i] < cum[i - 29:i + 1].mean() for i in n]), P4_chop=(eff < .2).to_numpy(), P5_quiet=q.to_numpy(bool))
di = days.get_indexer(T.inn.dt.floor("D")); r, w = T.r.to_numpy(), (T.r * T.k).to_numpy(); h1 = (T.inn < SPLIT).to_numpy(); rg = np.random.default_rng(2); yrs = len(days) / 365
def eq(keep): e = pd.Series(np.where(keep, w, 0), T.out).sort_index().cumsum(); return w[keep].sum() / yrs, (e - e.cummax()).min()
a, b = eq(np.ones(len(T), bool)); print(f"{len(T)} trades, {r.mean():+.3f}R each, {a:+.1f}%/yr, worst drawdown {b:.1f}% (profit booked at exit)\n"); wins = []
for nm, m in M.items():
    s = m[di]; sk = r[s].mean(); ctl = np.array([r[np.roll(m, int(x))[di]].mean() for x in rg.integers(20, len(days) - 20, 2000)]); pv = (1 + (ctl <= sk).sum()) / 2001; x1, x2 = r[s & h1].mean(), r[s & ~h1].mean(); y, dd = eq(~s); ok = x1 < 0 and x2 < 0 and pv < .01; wins += [nm] if ok else []
    print(f"  {nm:<10} paused {m.mean()*100:2.0f}% of days, skips {s.sum():4d} trades averaging {sk:+.3f}R (halves {x1:+.3f} / {x2:+.3f}); random pauses {ctl.mean():+.3f}R, p {pv:.3f} | account {y:+.1f}%/yr, drawdown {dd:.1f}%  -> {'PASS' if ok else 'REJECT'}")
pr = np.array([zr[i - 1] if i else np.nan for i in np.searchsorted(zo, T.inn.to_numpy(), side="right")]); l5 = np.array([i >= 5 and (zr[i - 5:i] <= 0).all() for i in np.searchsorted(zo, T.inn.to_numpy(), side="right")])
print(f"\n  (info) next trade after a win {r[pr>0].mean():+.3f}R ({(r[pr>0]>0).mean()*100:.0f}% win), after a loss {r[pr<=0].mean():+.3f}R ({(r[pr<=0]>0).mean()*100:.0f}% win), after 5+ losses in a row {r[l5].mean():+.3f}R ({(r[l5]>0).mean()*100:.0f}% win, {l5.sum()} trades)")
print("  VERDICT:", ", ".join(wins) or "no switch knows when to stop")
