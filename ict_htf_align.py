#!/usr/bin/env python3
"""ict_htf_align.py -- 1h zone setups aligned with the daily trend (Dante, 4 Dec 2026). Fixed before running.
  filter   daily Supertrend(10,3) + structure (the book's tested rule), value at the PREVIOUS daily close;
           longs only when +1, shorts only when -1, nothing when flat
  setups   (1) order-block first revisit, 1h  -- exactly ict_ob.py (fixed): limit at the zone edge, stop OB far side
           (2) breaker traded through the zone, 1h -- exactly ict_breaker_flip.py (fixed): next-open entry
  trade    2R, 48 bars, 0.17% round trip; one trade per coin; skipped setups never block a coin
  control  20 random bars, same coin/side/stop %, AND only on hours where the filter allowed that side
  pass     monthly t > 2.2, both halves > 0, AND average R after fees > 0 (must make money)"""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, ict_eqhl as Q, ict_ob as OB, hist_test as HT, level_bos as LB
def structure(h, l, c):
    sh, sl = LB.swings(h, l); st = np.full(len(c), np.nan); s = np.nan
    for t in range(1, len(c)):
        if np.isfinite(sh[t - 1]) and c[t] > sh[t - 1]: s = 1.0
        elif np.isfinite(sl[t - 1]) and c[t] < sl[t - 1]: s = -1.0
        st[t] = s
    return st
def hourly_filter(d1):
    d = d1.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    st, ms = HT.supertrend_dir(h, l, c), structure(h, l, c)
    f = pd.Series(np.where(np.isfinite(st) & np.isfinite(ms), np.where(st == ms, st, 0.0), np.nan), index=d.index)
    f.index = f.index + pd.Timedelta(days=1)                 # day D's close governs the hours of D+1
    return f.reindex(d1.index.normalize()).to_numpy()
def trades(o, h, l, c, mode):
    n = len(c)
    for t, ob_side, zh, zl in OB.setups(o, h, l, c):
        if mode == "revisit":
            edge = zh if ob_side > 0 else zl; stop = zl if ob_side > 0 else zh
            i = next((j for j in range(t + 1, min(t + 101, n - 1)) if (l[j] <= edge if ob_side > 0 else h[j] >= edge)), None)
            if i is None: continue
            e = min(edge, o[i]) if ob_side > 0 else max(edge, o[i])
            yield i, ob_side, e, stop, "limit"
        else:
            b = next((j for j in range(t + 1, min(t + 101, n - 1)) if (c[j] < zl if ob_side > 0 else c[j] > zh)), None)
            if b is None: continue
            edge = zl if ob_side > 0 else zh; fade_stop = zh if ob_side > 0 else zl
            i = next((j for j in range(b + 1, min(b + 101, n - 1)) if (h[j] >= edge if ob_side > 0 else l[j] <= edge)), None)
            if i is None or i + 1 >= n - 1: continue
            i += 1; e = o[i]; yield i, ob_side, e, e - ob_side * abs(fade_stop - edge), "market"
def run(mode, rg):
    rows = []
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, 1)
        if d is None or len(d) < 1000: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); n = len(c)
        F = hourly_filter(d); busy = -1
        allowed = {s: np.flatnonzero(F[100:n - Q.MAXB - 1] == s) + 100 for s in (1, -1)}
        for i, side, e, stop, kind in sorted(trades(o, h, l, c, mode), key=lambda x: x[0]):
            if i <= busy or not np.isfinite(e) or F[i] != side: continue
            r = OB.limit_resolve(o, h, l, c, i, side, e, stop) if kind == "limit" else Q.resolve(o, h, l, c, i, side, stop)
            if r is None: continue
            busy = OB.exit_bar(h, l, c, i, side, e, stop); pct = abs(stop - e) / e; ctl = []
            if len(allowed[side]) == 0: continue
            for s in rg.choice(allowed[side], 20):
                cr = Q.resolve(o, h, l, c, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr)
            rows.append((d.index[i], side, r, np.mean(ctl), pct))
    df = pd.DataFrame(rows, columns=["ts", "side", "r", "ctrl", "pct"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > 2.2 and h1 > 0 and h2 > 0 and df.r.mean() > 0
    lab = {"revisit": "order-block revisit + daily trend", "flip": "breaker through zone + daily trend"}[mode]
    print(f"  {lab:<36}{len(df):6d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random(same filter) {df.ctrl.mean():+.3f}R"
          f"  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  {'PASS' if ok else 'REJECT'}")
    print("      by year: " + "  ".join(f"{y}: {g.r.mean():+.3f}R ({len(g)})" for y, g in df.groupby(df.ts.dt.year)))
if __name__ == "__main__":
    rg = np.random.default_rng(20261207)
    print("\n  1h zone setups aligned with the daily trend -- top 30, 2023-26\n")
    run("revisit", rg); run("flip", rg)
