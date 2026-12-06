#!/usr/bin/env python3
"""book_combined.py -- combined Sharpe of the 5 proven crypto strategies, 2023-26 (6 Dec 2026).
  legs     TREND = equal-risk blend of trend 10/40, Supertrend+structure, Turtle S2;  CARRY;  MOMENTUM (21-day)
  sources  momentum / trend 10/40 / carry: results/crypto_candidates_daily.csv (the audited sleeves);
           Supertrend+structure and Turtle S2: recomputed here with the same engine as their tests (top 30, daily)
  combine  each series scaled to equal volatility measured on the FIRST half only; legs equal risk; daily
  planning every result also shown with returns halved (live trading typically earns about half a backtest)"""
import math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import event_audit as EA, short_risk as SR, fvg_revisit as FV, hist_test as HT, turtle as TU, level_bos as LB
cand = pd.read_csv("results/crypto_candidates_daily.csv", index_col=0, parse_dates=True)
cols = {}
for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
    d = EA.load_bars(coin, 1).resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    if len(d) > 300: cols[coin] = d
idx = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in cols.values()])))
M = lambda f: pd.DataFrame({k: v[f] for k, v in cols.items()}).reindex(idx).to_numpy(float, copy=True)
H, L, C = M("high"), M("low"), M("close"); T, N = C.shape; R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1; FN = np.zeros((T, N))
def structure(h, l, c):
    sh, sl = LB.swings(h, l); st = np.full(len(c), np.nan); s = np.nan
    for t in range(1, len(c)):
        if np.isfinite(sh[t - 1]) and c[t] > sh[t - 1]: s = 1.0
        elif np.isfinite(sl[t - 1]) and c[t] < sl[t - 1]: s = -1.0
        st[t] = s
    return st
st = np.column_stack([HT.supertrend_dir(H[:, j], L[:, j], C[:, j]) for j in range(N)])
ms = np.column_stack([structure(H[:, j], L[:, j], C[:, j]) for j in range(N)])
stsig = np.where(np.isfinite(st) & np.isfinite(ms), np.where(st == ms, st, 0.0), np.nan)
tsig = np.column_stack([TU.positions(H[:, j], L[:, j], C[:, j], 55, 20) for j in range(N)])
S = pd.DataFrame({"trend 10/40": cand.trend, "carry": cand.carry, "momentum": cand.momentum})
S["Supertrend+structure"] = pd.Series(HT.vol_book(stsig, C, R, FN), index=idx)
S["Turtle S2"] = pd.Series(HT.vol_book(tsig, C, R, FN), index=idx)
S = S.dropna(); S = S[S.index >= S.index[0] + pd.Timedelta(days=60)]
mid = S.index[len(S) // 2]; S = S * (0.10 / math.sqrt(365) / S[S.index < mid].std())
sh = lambda x: x.mean() / x.std() * math.sqrt(365)
def row(name, x):
    eq = (1 + x).cumprod(); h = x - x.mean() / 2
    print(f"  {name:<34} Sharpe {sh(x):5.2f}   halves {sh(x[x.index < mid]):5.2f} / {sh(x[x.index >= mid]):5.2f}"
          f"   worst DD {(eq/eq.cummax()-1).min()*100:6.1f}%   planning (half returns) Sharpe {sh(h):5.2f}")
print(f"\n  Combined crypto book, {S.index[0].date()} -> {S.index[-1].date()} (each strategy at equal risk)\n")
for c in S: row(c, S[c])
print("\n  correlations:"); print("  " + S.corr().round(2).to_string().replace("\n", "\n  "))
trend3 = S[["trend 10/40", "Supertrend+structure", "Turtle S2"]].mean(axis=1); trend3 *= S["trend 10/40"].std() / trend3.std()
print()
row("OLD book: 10/40 + carry + momentum", S[["trend 10/40", "carry", "momentum"]].mean(axis=1))
row("NEW book: 3-rule trend + carry + mom", pd.concat([trend3, S.carry, S.momentum], axis=1).mean(axis=1))
row("all 5 at equal weight", S.mean(axis=1))
