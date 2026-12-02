#!/usr/bin/env python3
"""st_percoin.py -- does a Supertrend setting tuned PER COIN beat 10/3 for every coin? Fixed before running.
  rule     Supertrend(n, mult) + structure filter (st_structure rules), daily, top 30, 2023-26
  grid     n in {7, 10, 14, 20} x mult in {1.5, 2, 2.5, 3, 4}  (20 settings)
  tuned    WALK-FORWARD: every 91 days, for each coin pick the setting with the best Sharpe on that
           coin over the PAST 365 days only (fees included); trade it for the next 91 days
  global   same walk-forward, but one setting for all coins
  fixed    10/3 on every coin
  hindsight each coin's best setting over the WHOLE period (cheating, shown only to show the trap)
  book     hist_test.vol_book: equal volatility, gross 1, 0.085% per side
  verdict  tuned beats fixed: Sharpe higher in BOTH halves of the out-of-sample period"""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, hist_test as HT, level_bos as LB
GRID = [(n, m) for n in (7, 10, 14, 20) for m in (1.5, 2.0, 2.5, 3.0, 4.0)]
REFIT, LOOK = 91, 365
def structure(h, l, c):
    sh, sl = LB.swings(h, l); st = np.full(len(c), np.nan); s = np.nan
    for t in range(1, len(c)):
        if np.isfinite(sh[t - 1]) and c[t] > sh[t - 1]: s = 1.0
        elif np.isfinite(sl[t - 1]) and c[t] < sl[t - 1]: s = -1.0
        st[t] = s
    return st
coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30); cols = {}
for coin in coins:
    d = EA.load_bars(coin, 1).resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    if len(d) > 300: cols[coin] = d
idx = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in cols.values()])))
M = lambda f: pd.DataFrame({k: v[f] for k, v in cols.items()}).reindex(idx).to_numpy(float, copy=True)
H, L, C = M("high"), M("low"), M("close"); T, N = C.shape
R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1; FN = np.zeros((T, N)); names = list(cols)
MS = np.column_stack([structure(H[:, j], L[:, j], C[:, j]) for j in range(N)])
SIG = {}
for g in GRID:
    st = np.column_stack([HT.supertrend_dir(H[:, j], L[:, j], C[:, j], n=g[0], mult=g[1]) for j in range(N)])
    SIG[g] = np.where(np.isfinite(st) & np.isfinite(MS), np.where(st == MS, st, 0.0), np.nan)
def coin_ret(sig, j):   # per-coin daily P&L of the signal (held from t-1), fees on changes
    s = np.nan_to_num(np.r_[np.nan, sig[:-1, j]]); r = np.nan_to_num(R[:, j])
    return s * r - np.abs(np.diff(np.r_[0, s])) * HT.FEE
CR = {g: np.column_stack([coin_ret(SIG[g], j) for j in range(N)]) for g in GRID}
def sh(x): x = x[np.isfinite(x)]; return x.mean() / x.std() * math.sqrt(365) if len(x) > 30 and x.std() > 0 else -9
start = LOOK + 20; refits = list(range(start, T, REFIT))
tuned = np.full((T, N), np.nan); glob = np.full((T, N), np.nan); picks = {}
for r0 in refits:
    r1 = min(r0 + REFIT, T); w = slice(r0 - LOOK, r0)
    best_g = max(GRID, key=lambda g: sh(CR[g][w].mean(axis=1)))
    glob[r0:r1] = SIG[best_g][r0:r1]
    for j in range(N):
        b = max(GRID, key=lambda g: sh(CR[g][w, j])); tuned[r0:r1, j] = SIG[b][r0:r1, j]
        picks.setdefault(names[j], []).append(b)
hind = np.column_stack([SIG[max(GRID, key=lambda g: sh(CR[g][:, j]))][:, j] for j in range(N)])
oos = idx >= idx[start]; half = idx[start] + (idx[-1] - idx[start]) / 2
print(f"\n  Supertrend + structure, per-coin settings, walk-forward (daily, {N} coins)")
print(f"  out of sample: {idx[start].date()} -> {idx[-1].date()}, refit every {REFIT} days on the past {LOOK}\n")
print(f"  {'':<34}{'Sharpe':>8}{'1st half':>10}{'2nd half':>10}{'%/yr':>8}{'worst DD':>10}")
res = {}
for name, sig in (("fixed 10/3 on every coin", SIG[(10, 3.0)]), ("one setting, walk-forward", glob),
                  ("per-coin setting, walk-forward", tuned), ("per-coin, HINDSIGHT (cheating)", hind)):
    b = HT.vol_book(sig, C, R, FN); x = b[oos]; d = idx[oos]
    a, z = x[d < half], x[d >= half]; eq = np.cumprod(1 + x)
    res[name] = (sh(x), sh(a), sh(z))
    print(f"  {name:<34}{sh(x):>8.2f}{sh(a):>10.2f}{sh(z):>10.2f}{x.mean()*365*100:>7.1f}%{(eq/np.maximum.accumulate(eq)-1).min()*100:>9.1f}%")
f, t = res["fixed 10/3 on every coin"], res["per-coin setting, walk-forward"]
print(f"\n  verdict: {'PASS' if t[1] > f[1] and t[2] > f[2] else 'REJECT'} (per-coin tuning vs fixed 10/3, both halves)")
print("\n  settings picked at each refit (ATR length / multiplier):")
for k in names[:8]:
    print(f"    {k:<9} " + "  ".join(f"{n}/{m:g}" for n, m in picks[k]))
from collections import Counter
same = np.mean([Counter(v).most_common(1)[0][1] / len(v) for v in picks.values()])
print(f"  on average a coin kept its most common setting {same*100:.0f}% of the time")
