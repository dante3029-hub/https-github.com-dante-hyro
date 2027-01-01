#!/usr/bin/env python3
"""helix_quantum3.py -- HELIX exp 4, PRE-REGISTERED 1 Jan 2027 before any real-data run. Quantum kernel on the LIVE Supertrend system
(4h + 8h, daily filter, volume > 1.5x, new exit; 25 coins). Quantum tries 6 and 7, so the bar is t > 3.0.
EXIT  once every 24h while a trade is open, predict how much R is still to come; if below zero, close at the next open. Inputs: open
      R, best R so far, days held, distance to the trailing stop (R), coin 3-day move, market 3-day move (both in the trade's
      direction), volume ratio, 8h-or-4h flag.
SIZE  risk 0.5x to 1.5x of normal by predicted R (rank within past predictions). Inputs at the signal: 3-day open-interest change, funding,
      taker delta of the flip candle, coin 7-day move, market 3-day move (last four in the trade's direction), volume ratio, volatility, how many
      coins fired together. OI is read one hour before the signal close.
RULES learn only from trades already closed, refit every 60 days, first 365 days train only. Rivals: ordinary RBF kernel, linear.
PASS  improvement in R per trade (SIZE: per unit of risk) over the live system: monthly t > 3.0, > 0 in both halves, and bigger than
      both rivals in both halves.  USAGE python3 helix_quantum3.py [--null | --plant]   (SIZE also runs on 25 coins; no OI/funding = dropped)"""
import sys, glob, numpy as np, pandas as pd
import helix_quantum as Q, helix_quantum2 as Q2, dante_st_system as D, dante_exit_test as XT
NULL, PLANT, BAR, LAM = "--null" in sys.argv, "--plant" in sys.argv, 3.0, float(next((a[6:] for a in sys.argv if a.startswith("--lam=")), .003)); RG = np.random.default_rng(5); KS = ("QNT", "RBF", "LIN")
REPO = "/home/claude/https-github.com-dante-hyro/"; D.simulate = XT.VARIANTS["B no TP1, ST flip only"]
def side_data(folder, tc, vc, cut):
    o = {}
    for f in glob.glob(REPO + folder + "/*.csv"): d = pd.read_csv(f); o[f.split("/")[-1].replace(cut, "")] = pd.Series(d[vc].to_numpy(float), pd.to_datetime(d[tc], unit="ms")).sort_index()
    return o
def asof(s, t): i = s.index.searchsorted(t, side="right") - 1; return s.iloc[i] if i >= 0 and t - s.index[i] < pd.Timedelta("2D") else np.nan
def collect():
    oi, fu = side_data("oi_data", "timestamp", "open_interest", "_oi_1h.csv"), side_data("funding_data", "ts", "rate", "_funding.csv"); _, _, V, DL = Q.load(); T, S = [], []
    for tf, h in (("4h", 4), ("8h", 8)):
        bars, raw = D.load(tf); df = D.run(bars, raw, tf, np.random.default_rng(1), 2).reset_index(drop=True); k = 24 // h; hd = pd.Timedelta(hours=h)
        L = np.log(pd.DataFrame({c: d.close for c, d in bars.items()})); mk = L.diff().mean(axis=1).cumsum(); m3, c3, c7, vol = mk.diff(3 * k), L.diff(3 * k), L.diff(7 * k), L.diff().rolling(20 * k).std()
        n = df.groupby(["ts", "side"]).r.transform("size"); P = {c: D.prep(d, raw[c], tf) for c, d in bars.items()}; fl = (DL.resample(tf).sum() / V.resample(tf).sum())
        for a in df.itertuples():
            d, p, s = bars[a.coin], P[a.coin], a.side; i = d.index.get_loc(a.ts); x = i + a.bars; e = p["o"][i + 1]; risk = a.pct * e; tid = len(T); fee = 2 * D.SIDE_FEE / a.pct; vr = p["v"] / p["vavg"]; end = d.index[min(x, len(d) - 1)] + hd
            o1 = asof(oi[a.coin], a.ts + hd - pd.Timedelta("1h")) if a.coin in oi else np.nan; o0 = asof(oi[a.coin], a.ts + hd - pd.Timedelta("73h")) if a.coin in oi else np.nan
            T.append((a.ts + hd, end, a.r, np.log(o1 / o0), s * 1e4 * asof(fu[a.coin], a.ts + hd) if a.coin in fu else np.nan, s * fl.at[a.ts, a.coin] if a.coin in fl else np.nan, s * c7.at[a.ts, a.coin], s * m3.at[a.ts], np.log(vr[i]), np.log(vol.at[a.ts, a.coin]), np.log(n[a.Index])))
            best = 0.
            for j in range(i + 1, x - 1):
                best = max(best, s * ((p["h"] if s > 0 else p["l"])[j] - e) / risk)
                if (j - i) % k: continue
                u, line = s * (p["c"][j] - e) / risk, D.stop_from_line(p, j, s); out = s * (p["o"][j + 1] - e) / risk - fee; t = d.index[j]
                S.append((tid, t + hd, end, a.r - out, out, u, best, (j - i) / k, s * (p["c"][j] - line) / risk, s * c3.at[t, a.coin], s * m3.at[t], np.log(max(vr[j], .05)), float(h == 8)))
    return pd.DataFrame(T, columns=["ts", "end", "r", *range(8)]), pd.DataFrame(S, columns=["tid", "ts", "end", "y", "out", *range(8)])
def predict(a, y):
    F = a[list(range(8))].to_numpy(float); pr = {k: np.full(len(a), np.nan) for k in KS}; rk = {k: np.full(len(a), np.nan) for k in KS}; t0 = a.ts.min() + pd.Timedelta(days=365)
    for c in pd.date_range(t0, a.ts.max(), freq="60D"):
        tr = np.flatnonzero(a.end < c); te = np.flatnonzero((a.ts >= c) & (a.ts < c + pd.Timedelta(days=60)))
        if len(tr) < 100 or not len(te): continue
        if len(tr) > 2500: tr = np.sort(np.random.default_rng(0).choice(tr, 2500, replace=False))
        m, sd = F[tr].mean(0), F[tr].std(0) + 1e-9; z = lambda A: np.clip((A - m) / sd, -2.5, 2.5) / 2.5; A, B = z(F[tr]), z(F[te]); yy = np.clip(y[tr], -2, 5); mu = yy.mean(); qa, qb = Q2.qstate(A), Q2.qstate(B)
        d2 = lambda U: ((U ** 2).sum(1)[:, None] + (A ** 2).sum(1) - 2 * U @ A.T); g = np.median(d2(A))
        for k, K, Kt in (("QNT", np.abs(qa @ qa.conj().T) ** 2, np.abs(qb @ qa.conj().T) ** 2), ("RBF", np.exp(-d2(A) / g), np.exp(-d2(B) / g)), ("LIN", A @ A.T, B @ A.T)):
            w = np.linalg.solve(K + LAM * np.trace(K) * np.eye(len(tr)), yy - mu); pr[k][te] = mu + Kt @ w; f = np.sort(mu + K @ w); rk[k][te] = np.searchsorted(f, pr[k][te]) / len(f)
    return pr, rk
def score(gain, ts, label, extra):
    h = (ts < ts.iloc[len(ts) // 2]).to_numpy(); res = {}
    for k in KS:
        g = gain[k]; t = Q2.cl_t(g, ts); res[k] = (t, g[h].mean(), g[~h].mean()); print(f"  {k}  change {g.mean():+.3f}R a trade (halves {res[k][1]:+.3f} / {res[k][2]:+.3f}), t {t:+.2f}  {extra[k]}")
    v = res["QNT"]; ok = v[0] > BAR and all(v[i] > max(0, res["RBF"][i], res["LIN"][i]) for i in (1, 2)); print(f"  -> {label}:", "PASS" if ok else "REJECT", flush=True)
if __name__ == "__main__":
    T, S = collect(); S = S.dropna().reset_index(drop=True); T = T.sort_values('ts'); y = S.y.to_numpy().copy(); note = " (SCRAMBLED)" if NULL else " (PLANTED)" if PLANT else ""
    if PLANT: # trades whose coin and market disagree from here on give back 1.5R
        f = np.sign(S[4] - S[4].median()) * np.sign(S[5] - S[5].median()); y = y + 1.5 * (f - f.mean()).to_numpy()
    if NULL: y = RG.permutation(y); 
    pr, _ = predict(S, y); tid = S.tid.to_numpy(); live = T.ts >= S.ts.min() + pd.Timedelta(days=365); tt = T[live]; gain, ex = {}, {}
    for k in KS:
        cutm = pr[k] < 0; first = pd.Series(np.flatnonzero(cutm), tid[cutm]).groupby(level=0).first(); first = first[first.index.isin(tt.index)]; g = pd.Series(0., tt.index); g[first.index] = -y[first.to_numpy()]; gain[k] = g.to_numpy(); ex[k] = f"closes {len(first)} of {len(tt)} early"
    print(f"\n== EXIT{note} == live system {tt.r.mean():+.3f}R a trade, {len(tt)} trades from {tt.ts.min().date()}, {len(S)} daily check-ins"); score(gain, tt.ts, "EXIT", ex)
    U = T.replace([np.inf, -np.inf], np.nan).dropna().sort_values("ts").reset_index(drop=True); r = U.r.to_numpy().copy()
    if PLANT: r = r + 1.2 * np.sign((U[0] - U[0].median()) * (U[1] - U[1].median())).to_numpy()
    if NULL: r = RG.permutation(r)
    _, rk = predict(U, r); ok = np.isfinite(rk["QNT"]); gain, ex = {}, {}
    for k in KS: w = rk[k][ok] + .5; gain[k] = (w / w.mean() - 1) * r[ok]; ex[k] = f"sized {np.average(r[ok], weights=w):+.3f}R per unit of risk"
    print(f"\n== SIZE{note} == same size {r[ok].mean():+.3f}R a trade, {ok.sum()} trades with OI and funding"); score(gain, U.ts[ok].reset_index(drop=True), "SIZE", ex)
