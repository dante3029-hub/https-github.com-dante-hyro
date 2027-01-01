#!/usr/bin/env python3
"""prove_it.py -- PRE-REGISTERED 1 Jan 2027. Aim: keep the profit of the tight (0.25x) stop, lose its long losing stretch. Live 4h + 8h signals.
Everything pays 0.085%/side PLUS 0.10% extra slippage on every stop (tight stops get jumped), the live system included.
 LIVE     normal stop (the system now)            TIGHT    starting stop at 0.25x the normal distance (about 2.3% on 4h)
 REENTER  TIGHT; if stopped while the Supertrend still agrees and a candle closes back beyond the first entry, go again (max 2 more)
 PROBE    start with a QUARTER position and the normal stop; buy the other three quarters only after a close 0.25x the normal distance in
          profit. Bad trades stay small, good ones earn full size.
 FILTER   TIGHT, minus the third of trades a model likes least. Model (ridge + small boosted trees, learns only from closed trades, refit every
          60 days, first year learn only) sees: weekday, hour, volume ratio, stop distance, coin 7-day and market 3-day move (trade direction),
          age of the daily trend, Supertrend flips in the last 60 candles (whipsaw), distance from the daily average price.
JUDGED  all versions are scaled to the SAME worst drawdown as LIVE, then monthly profit compared. PASS: t > 2.5 and ahead in both halves (split
 2025-01-05), on 4h + 8h together; a pass goes to the unseen 2019-23 data, not to real money. FILTER is compared from its first live year on."""
import numpy as np, pandas as pd, dante_st_system as D
from sklearn.ensemble import HistGradientBoostingRegressor as GB
SL, FEE, SPLIT = .001, D.SIDE_FEE, pd.Timestamp("2025-01-05")
def leg(P, f, side, e, stop, be_add=None):
    """one position from the open of bar f; returns exit bar, exit price, stopped?, bar where close first reached be_add"""
    o, h, l, c, tr = (P[k] for k in ("o", "h", "l", "c", "tr")); n = len(c); nxt = False; add = None
    for j in range(f, n):
        if nxt: return j, o[j], False, add
        if (l[j] <= stop) if side > 0 else (h[j] >= stop): return j, (stop if j == f else (min(stop, o[j]) if side > 0 else max(stop, o[j]))) * (1 - side * SL), True, add
        if be_add is not None and add is None and side * (c[j] - be_add) >= 0: add = j
        ns = D.stop_from_line(P, j, side)
        if np.isfinite(ns) and tr[j] == side: stop = max(stop, ns) if side > 0 else min(stop, ns)
        nxt = tr[j] == -side
    return n - 1, c[n - 1], False, add
def make(kind):
    def sim(P, i, side, stop0):
        o, c, tr = P["o"], P["c"], P["tr"]; n = len(c); f = i + 1
        if f >= n - 1: return None
        e = o[f]; full = (e - stop0) * side
        if not (np.isfinite(e) and full > 0): return None
        if kind == "LIVE": x, px, _, _ = leg(P, f, side, e, stop0); return (side * (px - e) - 2 * FEE * e) / full, x
        if kind == "PROBE":
            x, px, _, a = leg(P, f, side, e, stop0, e + side * .25 * full); r = .25 * (side * (px - e) - 2 * FEE * e) / full
            if a is not None and a + 1 < x: r += .75 * (side * (px - o[a + 1]) - 2 * FEE * e) / full
            return r, x
        d = .25 * full; x, px, st, _ = leg(P, f, side, e, e - side * d); r = (side * (px - e) - 2 * FEE * e) / d; go = 2 if kind == "REENTER" else 0; j = x
        while go and st:
            while j < n - 2 and tr[j] == side and side * (c[j] - e) <= 0: j += 1
            if j >= n - 2 or tr[j] != side: break
            e2 = o[j + 1]; x, px, st, _ = leg(P, j + 1, side, e2, e2 - side * d); r += (side * (px - e2) - 2 * FEE * e2) / d; go -= 1; j = x
        return r, x
    return sim
def build(kind):
    D.simulate = make(kind); o = []
    for tf, h, k in (("4h", 4, .5), ("8h", 8, .35)):
        bars, raw = DATA[tf]; d = D.run(bars, raw, tf, np.random.default_rng(1), 1); d["inn"], d["out"], d["k"], d["tf"] = d.ts + pd.Timedelta(hours=h), d.ts + pd.to_timedelta((d.bars + 1) * h, "h"), k, tf; o.append(d)
    return pd.concat(o).sort_values(["inn", "coin", "tf"]).reset_index(drop=True)
def features(T):
    F = []; X = {}
    for tf, h in (("4h", 4), ("8h", 8)):
        bars, raw = DATA[tf]; L = np.log(pd.DataFrame({c: d.close for c, d in bars.items()})); k = 24 // h; X[tf] = (bars, {c: D.prep(d, raw[c], tf) for c, d in bars.items()}, L.diff(7 * k), L.diff().mean(axis=1).cumsum().diff(3 * k), L - L.rolling(20 * k).mean())
    for a in T.itertuples():
        bars, P, c7, m3, ma = X[a.tf]; p = P[a.coin]; i = bars[a.coin].index.get_loc(a.ts); dl = np.nan_to_num(p["daily"][:i + 1]); ch = np.flatnonzero(dl != dl[-1]); w, hr = 2 * np.pi * a.inn.dayofweek / 7, 2 * np.pi * a.inn.hour / 24
        F.append([np.sin(w), np.cos(w), np.sin(hr), np.cos(hr), np.log(p["v"][i] / p["vavg"][i]), np.log(a.pct), a.side * c7.at[a.ts, a.coin], a.side * m3.at[a.ts], np.log(i - ch[-1] if len(ch) else i + 1), (np.diff(p["tr"][max(0, i - 60):i + 1]) != 0).sum(), a.side * ma.at[a.ts, a.coin], float(a.tf == "8h")])
    return np.nan_to_num(np.array(F, float))
def learn(T, F):
    keep = np.zeros(len(T), bool); used = keep.copy(); y = np.clip(T.r.to_numpy(), -1.2, 6)
    for m in pd.date_range(T.inn.min() + pd.Timedelta(days=365), T.inn.max(), freq="60D"):
        tr, te = (T.out < m).to_numpy(), ((T.inn >= m) & (T.inn < m + pd.Timedelta(days=60))).to_numpy()
        if not te.any(): continue
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9; Z = np.clip((F - mu) / sd, -3, 3); b = np.linalg.solve(Z[tr].T @ Z[tr] + .2 * tr.sum() * np.eye(F.shape[1]), Z[tr].T @ (y[tr] - y[tr].mean())); g = GB(max_iter=40, learning_rate=.05, max_leaf_nodes=4, min_samples_leaf=40, early_stopping=False, random_state=0).fit(F[tr], y[tr])
        s = lambda v: (v - v[tr].mean()) / (v[tr].std() + 1e-12); q = s(Z @ b) + s(g.predict(F)); used |= te; keep |= te & (q > np.quantile(q[tr], 1 / 3))
    return keep, used
def curve(T): e = pd.Series((T.r * T.k).to_numpy(), T.out).groupby(level=0).sum().sort_index(); return e, (e.cumsum() - e.cumsum().cummax().clip(lower=0)).min()
def under(e): c = e.cumsum(); d = c.groupby(c.index.floor("D")).last().resample("D").ffill(); u = d < d.cummax() - 1e-9; return int(u.groupby((~u).cumsum()).sum().max())
def report(nm, T, base, judge=True):
    e, dd = curve(T); eb, db = curve(base); s = db / dd; idx = pd.period_range(eb.index.min(), eb.index.max(), freq="M"); m = lambda q: q.groupby(q.index.to_period("M")).sum().reindex(idx, fill_value=0); x = m(e) * s - m(eb); h = idx < SPLIT.to_period("M"); t = x.mean() / (x.std() / len(x) ** .5) if x.std() > 1e-12 else 0; run = mx = 0
    for r in T.r: run = run + 1 if r <= 0 else 0; mx = max(mx, run)
    y = len(idx) / 12; print(f"  {nm:<15} {len(T):4d} trades  win {100*(T.r>0).mean():2.0f}%  avg {T.r.mean():+.3f}R  {e.sum()/y:+5.1f}%/yr  worst drop {dd:5.1f}%  losing run {mx:2d}  longest time under water {under(e):3d} days | SAME DROP as live: risk x{s:.2f} -> {e.sum()*s/y:+5.1f}%/yr, vs live {x[h].sum():+.1f} / {x[~h].sum():+.1f}%, t {t:+.2f}", flush=True)
    return judge and t > 2.5 and x[h].sum() > 0 and x[~h].sum() > 0
if __name__ == "__main__":
    DATA = {tf: D.load(tf) for tf in ("4h", "8h")}; B = {k: build(k) for k in ("LIVE", "TIGHT", "REENTER", "PROBE")}; w = [k for k in B if report(k, B[k], B["LIVE"], k != "LIVE")]; T = B["TIGHT"]; F = features(T); keep, used = learn(T, F); st = T.inn[used].min(); print(f"\n  FILTER, judged from {st.date()}:"); lv = B["LIVE"][B["LIVE"].inn >= st]
    report("LIVE", lv, lv, False); report("TIGHT", T[used], lv, False); w += ["FILTER"] if report("FILTER", T[keep], lv) else []; print(f"  filter kept {T.r[keep].mean():+.3f}R a trade, dropped {T.r[used & ~keep].mean():+.3f}R"); print("\n  VERDICT:", ", ".join(w) or "none beats the live system at the same drawdown")
    a = B["TIGHT"].merge(B["LIVE"][["ts", "coin", "tf", "r"]], on=["ts", "coin", "tf"], suffixes=("", "_live")); q = a.r < -.9; print(f"  (info) trades the tight stop killed: {q.sum()}; the live stop made {a.r_live[q].mean():+.3f}R on those, {a.r_live[~q].mean():+.3f}R on the survivors")
