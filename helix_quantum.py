#!/usr/bin/env python3
"""helix_quantum.py -- HELIX exp 2, PRE-REGISTERED 1 Jan 2027 before any real-data run.
QUESTION  Do exotic models find anything in our price/volume/taker-flow data that a plain linear model misses?
DATA      63 coins, 1h -> daily (00 UTC), 2023-26. 8 inputs per coin-day, ranked across coins to -1..1: 1/3/7/21-day return,
          20-day vol, volume vs 20-day average, taker delta/volume over 1 and 7 days. All known at the close of day d.
TARGET    rank across coins of the return from open d+1 to open d+4 (excess over the average coin, / 20-day vol).
MODELS    LIN   ridge on the 8 inputs (the simple rival)
          QNT   simulated 8-qubit circuit: inputs as rotation angles, 3 rounds of fixed random rotations + ZZ entangling with
                re-upload; the 8 <Z> and 28 <ZZ> readings (plus the 8 inputs) into ridge
          SIG   path signature (levels 1-3) of the last 7 days' path of price, taker delta, volume at 6h steps; + inputs, ridge
          GBT   gradient-boosted trees on the 8 inputs (the ordinary nonlinear rival)
WALK      expanding training, refit every 60 days, first 365 days train only, 4-day gap. Ridge strength fixed (no tuning).
REPORT    daily rank IC; net = long top 6 / short bottom 6, 3-day hold, 0.085%/side (funding NOT charged: info).
BAR       (3 challengers, strict) IC beats LIN with t > 2.5 (Newey-West, 5 lags) and in both halves of the test, AND its net
          return per trade is > 0 in both halves with t > 2.5 on non-overlapping trades. Otherwise deleted.
SELFTEST  noise -> nobody passes; planted pattern only visible through an interaction -> QNT and GBT see it, LIN doesn't."""
import sys, glob, os, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
H, GAP, FIRST, STEP, FEE, K = 3, 4, 365, 60, 0.00085, 6
def xr(A): return (A.rank(axis=1, pct=True) - .5) * 2
def load():
    o, c, v, dl = {}, {}, {}, {}
    for f in sorted(glob.glob("/home/claude/https-github.com-dante-hyro/taker_data/*_1h.csv")):
        d = pd.read_csv(f, usecols=["open_time", "open", "close", "volume", "delta"]); d.index = pd.to_datetime(d.pop("open_time"), unit="ms")
        d = d[~d.index.duplicated()].sort_index(); k = os.path.basename(f)[:-7]
        o[k], c[k] = d.open, d.close; v[k] = d.volume * d.close; dl[k] = d.delta * d.close
    return [pd.DataFrame(x) for x in (o, c, v, dl)]
def signature(P):                                                  # P: n x steps x dim increments -> levels 1..3
    n, T, m = P.shape; s1 = np.zeros((n, m)); s2 = np.zeros((n, m, m)); s3 = np.zeros((n, m, m, m))
    for t in range(T):
        x = P[:, t]; xx = np.einsum("ni,nj->nij", x, x)
        s3 += np.einsum("nij,nk->nijk", s2, x) + np.einsum("ni,njk->nijk", s1, xx) / 2 + np.einsum("nij,nk->nijk", xx, x) / 6
        s2 += np.einsum("ni,nj->nij", s1, x) + xx / 2; s1 = s1 + x
    return np.c_[s1, s2.reshape(n, -1), s3.reshape(n, -1)]
def quantum(X, q=8, rounds=3, seed=42):
    rg = np.random.default_rng(seed); bits = (np.arange(2 ** q)[:, None] >> np.arange(q)) & 1; z = 1 - 2 * bits
    W = rg.uniform(-np.pi, np.pi, (rounds, q)); J = rg.uniform(-np.pi / 2, np.pi / 2, (rounds, q, q)); scale = rg.uniform(.5, 1.5, (rounds, q))
    phase = [np.exp(-1j * np.einsum("bi,ij,bj->b", z, np.triu(J[r], 1), z) / 2) for r in range(rounds)]; out = []
    for s in range(0, len(X), 8192):
        x = X[s:s + 8192]; psi = np.zeros((len(x), 2 ** q), np.complex64); psi[:, 0] = 1
        for r in range(rounds):
            for i in range(q):                                     # RY(angle) on qubit i, then the fixed entangling phase
                a = (x[:, i] * np.pi / 2 * scale[r, i] + W[r, i]) / 2; p = psi.reshape(len(x), 2 ** (q - 1 - i), 2, 2 ** i)
                co, si = np.cos(a)[:, None, None], np.sin(a)[:, None, None]
                psi = np.stack([co * p[:, :, 0] - si * p[:, :, 1], si * p[:, :, 0] + co * p[:, :, 1]], 2).reshape(len(x), -1).astype(np.complex64)
            psi = psi * phase[r]
        for i in range(q):                                          # final fixed mixing so the phases become readable
            p = psi.reshape(len(x), 2 ** (q - 1 - i), 2, 2 ** i); psi = np.stack([p[:, :, 0] - 1j * p[:, :, 1], -1j * p[:, :, 0] + p[:, :, 1]], 2).reshape(len(x), -1) / np.sqrt(2)
        pr = np.abs(psi) ** 2; zz = np.stack([z[:, i] * z[:, j] for i in range(q) for j in range(i + 1, q)], 1); out.append(np.c_[pr @ z, pr @ zz])
    return np.concatenate(out)
def build(o, c, v, dl):
    D = c.resample("1D").last(); O = o.resample("1D").first(); V = v.resample("1D").sum(min_count=20); DL = dl.resample("1D").sum(min_count=20)
    L = np.log(D); vol = L.diff().rolling(20).std()
    F = [L.diff(k) for k in (1, 3, 7, 21)] + [vol, V / V.rolling(20).mean(), DL / V, DL.rolling(7).sum() / V.rolling(7).sum()]
    raw = O.shift(-1 - H) / O.shift(-1) - 1; y = xr(raw.sub(raw.mean(axis=1), axis=0) / vol)
    ok = np.isfinite(y.to_numpy()) & np.all([np.isfinite(f.to_numpy()) for f in F], axis=0); ok &= (ok.sum(1) >= 20)[:, None]
    di, ci = np.nonzero(ok); X = np.stack([xr(f.where(ok)).to_numpy()[di, ci] for f in F], 1)
    s6 = lambda A, how: getattr(A.resample("6h"), how)()
    p6 = np.log(s6(c, "last")).diff(); v6, d6 = s6(v, "sum"), s6(dl, "sum"); base = v6.rolling(80, min_periods=40).mean(); sd = p6.rolling(80, min_periods=40).std() * np.sqrt(28)
    inc = np.stack([(p6 / sd).to_numpy(), (d6 / base / 5).to_numpy(), (v6 / base / 28).to_numpy()], 2); inc = np.clip(np.nan_to_num(inc), -2, 2)
    end = p6.index.get_indexer(D.index[di] + pd.Timedelta("18h")); P = np.stack([inc[end - 27 + t, ci] for t in range(28)], 1)
    return X, y.to_numpy()[di, ci], raw.to_numpy()[di, ci], di, ci, D.index, P
def zfit(A, tr): m, s = A[tr].mean(0), A[tr].std(0) + 1e-9; return np.clip((A - m) / s, -6, 6)
def walk(feats, X, y, di):
    days = np.unique(di); pred = {k: np.full(len(y), np.nan) for k in [*feats, "GBT"]}
    for s in range(days[0] + FIRST, days[-1] + 1, STEP):
        tr, te = di < s - GAP, (di >= s) & (di < s + STEP)
        if not te.any(): continue
        for k, A in feats.items():
            B = zfit(A, tr); G = B[tr].T @ B[tr]; w = np.linalg.solve(G + np.eye(B.shape[1]) * .01 * tr.sum(), B[tr].T @ y[tr]); pred[k][te] = B[te] @ w
        pred["GBT"][te] = HistGradientBoostingRegressor(max_iter=150, learning_rate=.04, max_leaf_nodes=12, min_samples_leaf=300, early_stopping=False, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    return pred
def nw(x, L=5):
    x = np.asarray(x); e = x - x.mean(); n = len(x); g = (e @ e) / n + 2 * sum((1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n for l in range(1, L + 1)); return x.mean() / np.sqrt(g / n)
def judge(pred, y, raw, di, show=True):
    R = {}
    for k, p in pred.items():
        g = pd.DataFrame(dict(d=di, p=p, y=y, r=raw)).dropna(); ic, pn = {}, {}
        for d, q in g.groupby("d"):
            ic[d] = np.corrcoef(q.p.rank(), q.y)[0, 1]; q = q.sort_values("p"); pn[d] = q.r.iloc[-K:].mean() - q.r.iloc[:K].mean() - 4 * FEE
        R[k] = (pd.Series(ic), pd.Series(pn))
    wins = []; L = R["LIN"][0]; h = len(L) // 2
    for k, (ic, pn) in R.items():
        df = (ic - L).to_numpy(); n3 = pn.to_numpy()[::H]; t2 = n3.mean() / (n3.std(ddof=1) / np.sqrt(len(n3))); t1 = nw(df) if k != "LIN" else np.nan
        a, b = pn.iloc[:h].mean(), pn.iloc[h:].mean(); good = k != "LIN" and t1 > 2.5 and df[:h].mean() > 0 and df[h:].mean() > 0 and a > 0 and b > 0 and t2 > 2.5
        if good: wins.append(k)
        if show: print(f"  {k}  IC {ic.mean():+.4f} (halves {ic.iloc[:h].mean():+.4f} / {ic.iloc[h:].mean():+.4f}, t {nw(ic):+.2f})  vs LIN t {t1:+.2f}  | net {pn.mean()*100:+.2f}% a trade (halves {a*100:+.2f} / {b*100:+.2f}), t {t2:+.2f}" + ("" if k == "LIN" else "  -> " + ("PASS" if good else "REJECT")), flush=True)
    return wins, R
if __name__ == "__main__":
    X, y, raw, di, ci, idx, P = build(*load()); S = signature(P); Q = quantum(X); feats = dict(LIN=X, QNT=np.c_[X, Q], SIG=np.c_[X, S])
    if "--selftest" in sys.argv:
        rg = np.random.default_rng(1); ok = True
        for nm, sig in (("noise", 0 * y), ("hidden interaction", .9 * X[:, 0] * X[:, 6])):
            t = sig + rg.normal(0, 1, len(y)); t = (pd.Series(t).groupby(di).rank(pct=True).to_numpy() - .5) * 2; print(f" {nm}:"); w, R = judge(walk(feats, X, t, di), t, t * .03, di)
            ok &= (w == []) if nm == "noise" else {"QNT", "GBT"} <= set(w)
        print("  SELFTEST", "OK" if ok else "FAILED"); sys.exit(0 if ok else 1)
    print(f"{len(y)} coin-days, {len(set(ci))} coins, {idx[di.min()].date()} to {idx[di.max()].date()}"); w, _ = judge(walk(feats, X, y, di), y, raw, di); print("  PRE-REGISTERED VERDICT:", ", ".join(w) or "no exotic model beats the simple one")
