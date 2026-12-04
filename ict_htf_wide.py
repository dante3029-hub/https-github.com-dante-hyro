#!/usr/bin/env python3
"""ict_htf_wide.py -- the aligned 1h setups with a WIDER stop (Dante, 4 Dec 2026). Fixed before running.
  setups   exactly ict_htf_align.py (OB revisit, breaker through zone; daily Supertrend+structure filter)
  stop     the farther of: the original zone stop, or 1 x daily ATR14 (previous daily close) from entry
  trade    2R target, 48 bars max (unchanged), one trade per coin
  fees     verdict at 0.17% round trip (as everything else). Also shown, for information only: 0.12% for the
           OB revisit, whose entry is a limit order (maker entry, taker exit)
  control  20 random bars from hours the filter allowed, same side and stop %
  pass     monthly t > 2.2, both halves > 0, AND average R after 0.17% fees > 0"""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, ict_eqhl as Q, ict_ob as OB, ict_htf_align as A
def daily_atr_hourly(d1):
    d = d1.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close")); pc = np.r_[np.nan, c[:-1]]
    a = pd.Series(pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).ewm(alpha=1/14, adjust=False).mean().to_numpy(), index=d.index)
    a.index = a.index + pd.Timedelta(days=1)
    return a.reindex(d1.index.normalize()).to_numpy()
def run(mode, rg):
    rows = []
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, 1)
        if d is None or len(d) < 1000: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); n = len(c)
        F = A.hourly_filter(d); DA = daily_atr_hourly(d); busy = -1
        allowed = {s: np.flatnonzero(F[100:n - Q.MAXB - 1] == s) + 100 for s in (1, -1)}
        for i, side, e, stop, kind in sorted(A.trades(o, h, l, c, mode), key=lambda x: x[0]):
            if i <= busy or not np.isfinite(e) or F[i] != side or not np.isfinite(DA[i]): continue
            wide = e - side * DA[i]
            stop = min(stop, wide) if side > 0 else max(stop, wide)
            r = OB.limit_resolve(o, h, l, c, i, side, e, stop) if kind == "limit" else Q.resolve(o, h, l, c, i, side, stop)
            if r is None: continue
            busy = OB.exit_bar(h, l, c, i, side, e, stop); pct = abs(stop - e) / e
            r_maker = r + (0.0017 - 0.0012) / pct if kind == "limit" else r
            ctl = []
            for s in rg.choice(allowed[side], 20):
                cr = Q.resolve(o, h, l, c, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr)
            rows.append((d.index[i], side, r, r_maker, np.mean(ctl), pct))
    df = pd.DataFrame(rows, columns=["ts", "side", "r", "rm", "ctrl", "pct"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > 2.2 and h1 > 0 and h2 > 0 and df.r.mean() > 0
    lab = {"revisit": "OB revisit, wide stop", "flip": "breaker through zone, wide stop"}[mode]
    print(f"  {lab:<32}{len(df):6d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R"
          f"  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  stop {df.pct.median()*100:.1f}%  {'PASS' if ok else 'REJECT'}")
    if mode == "revisit": print(f"      with a maker (limit) entry, 0.12% round trip: avg {df.rm.mean():+.3f}R")
    print("      by year: " + "  ".join(f"{y}: {g.r.mean():+.3f}R ({len(g)})" for y, g in df.groupby(df.ts.dt.year))
          + f"   timed out (48h): {(df.r.abs() < 1.9).mean()*100 - (df.r <= -0.99).mean()*0:.0f}% not at stop/target")
if __name__ == "__main__":
    rg = np.random.default_rng(20261208)
    print("\n  Aligned 1h zone setups, stop = farther of zone or 1 daily ATR -- top 30, 2023-26\n")
    run("revisit", rg); run("flip", rg)
