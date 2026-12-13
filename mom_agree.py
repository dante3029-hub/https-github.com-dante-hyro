#!/usr/bin/env python3
"""mom_agree.py -- does momentum do better if you only take picks that AGREE with the trend systems? (13 Dec 2026)
Rules fixed before running. Daily bars from taker_data 1h (63 coins, 2023-26).
  momentum  rank by 21-day return to the close of t-1; long top 6, short bottom 6; 7-day hold, 7 staggered slices
  trend     10/40 sign; Supertrend(10,3)+structure (3-bar swings); Turtle S2 (55/20, 2N); trend leg = average of the 3
  A  plain momentum (tested rule)
  B  momentum picks kept only if the trend leg agrees (leg > 0 for longs, < 0 for shorts); dropped slices sit in cash
  C  same, but agreement = trend 10/40 only
  fees 0.085% per side on turnover. Equal weight per name (0.5/6 per side per slice).
  Judge: B or C better Sharpe than A in BOTH halves, and the combined book (momentum + trend leg, equal risk) better.
"""
import os, math, numpy as np, pandas as pd
FEE = 0.00085
cols = {}
for f in sorted(os.listdir("taker_data")):
    if not f.endswith("_1h.csv"): continue
    d = pd.read_csv("taker_data/" + f, usecols=["open_time", "high", "low", "close"])
    d.index = pd.to_datetime(d.open_time, unit="ms"); d = d[~d.index.duplicated()].sort_index()
    d = d.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    if len(d) > 300: cols[f[:-7]] = d
idx = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in cols.values()])))
M = lambda k: pd.DataFrame({c: v[k] for c, v in cols.items()}).reindex(idx)
H, L, C = M("high"), M("low"), M("close")
R = C.pct_change()
names = list(C.columns)

def supertrend_dir(h, l, c, n=10, m=3.0):
    T = len(c); d = np.full(T, np.nan); pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, abs(h - pc), abs(l - pc)]), axis=0)
    a = np.nan; upp = dnp = np.nan; dirp = 1.0; cnt = 0
    for i in range(T):
        if not (np.isfinite(h[i]) and np.isfinite(c[i])): continue
        cnt += 1; a = tr[i] if not np.isfinite(a) else (a * (n - 1) + tr[i]) / n
        if cnt < n: continue
        hl2 = (h[i] + l[i]) / 2; up, dn = hl2 - m * a, hl2 + m * a
        if np.isfinite(upp) and np.isfinite(pc[i]):
            up = max(up, upp) if pc[i] > upp else up
            dn = min(dn, dnp) if pc[i] < dnp else dn
            dirp = 1.0 if (dirp < 0 and c[i] > dnp) else (-1.0 if (dirp > 0 and c[i] < upp) else dirp)
        upp, dnp = up, dn; d[i] = dirp
    return d

def structure(h, l, c, k=3):
    n = len(c); pend_h, pend_l = {}, {}
    for i in range(k, n - k):
        if h[i] == np.nanmax(h[i - k:i + k + 1]): pend_h.setdefault(i + k, h[i])
        if l[i] == np.nanmin(l[i - k:i + k + 1]): pend_l.setdefault(i + k, l[i])
    sh = sl = np.nan; out = np.full(n, np.nan); s = np.nan
    for t in range(n):
        if np.isfinite(sh) and c[t] > sh: s = 1.0
        elif np.isfinite(sl) and c[t] < sl: s = -1.0
        out[t] = s
        if t in pend_h: sh = pend_h[t]
        if t in pend_l: sl = pend_l[t]
    return out

def turtle(h, l, c):
    T = len(c); pos = np.full(T, np.nan)
    hiE = pd.Series(h).rolling(55).max().shift(1).to_numpy(); loE = pd.Series(l).rolling(55).min().shift(1).to_numpy()
    hiX = pd.Series(h).rolling(20).max().shift(1).to_numpy(); loX = pd.Series(l).rolling(20).min().shift(1).to_numpy()
    pc = np.r_[np.nan, c[:-1]]; tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    N = pd.Series(tr).rolling(20).mean().to_numpy(); p, e, en = 0.0, np.nan, np.nan
    for t in range(T):
        if not (np.isfinite(c[t]) and np.isfinite(hiE[t]) and np.isfinite(N[t])): continue
        if p > 0 and (c[t] < loX[t] or c[t] < e - 2 * en): p = 0.0
        elif p < 0 and (c[t] > hiX[t] or c[t] > e + 2 * en): p = 0.0
        if p == 0:
            if c[t] > hiE[t]: p, e, en = 1.0, c[t], N[t]
            elif c[t] < loE[t]: p, e, en = -1.0, c[t], N[t]
        pos[t] = p
    return pos

t1040 = np.sign(C.rolling(10).mean() - C.rolling(40).mean())
st = pd.DataFrame({k: supertrend_dir(H[k].to_numpy(), L[k].to_numpy(), C[k].to_numpy()) for k in names}, index=idx)
ms = pd.DataFrame({k: structure(H[k].to_numpy(), L[k].to_numpy(), C[k].to_numpy()) for k in names}, index=idx)
sts = st.where(st == ms, 0.0).where(ms.notna())
tu = pd.DataFrame({k: turtle(H[k].to_numpy(), L[k].to_numpy(), C[k].to_numpy()) for k in names}, index=idx)
leg = pd.concat([t1040, sts, tu]).groupby(level=0).mean()   # trend leg per coin (-1..1), known at close t

# signals at close t-1 -> held over day t
mom = C / C.shift(21) - 1
def picks(agree=None):
    """daily slice: +1 top 6, -1 bottom 6 (by mom at close), optionally dropped if the trend measure disagrees."""
    rk = mom.rank(axis=1, ascending=False); cnt = mom.notna().sum(axis=1)
    s = pd.DataFrame(0.0, index=idx, columns=names)
    s[rk.le(6)] = 1.0
    s[rk.gt(cnt.values[:, None] - 6) & mom.notna()] = -1.0
    s[cnt < 12] = 0.0
    if agree is not None:
        s = s.where(np.sign(s) == np.sign(agree.reindex_like(s).fillna(0)), 0.0)
    return s
def book(s):
    w = s.rolling(7, min_periods=1).sum() / 7 * (0.5 / 6)      # 7 staggered slices
    w = w.shift(1)                                                # decided at close t-1, held over t
    gross = (w * R).sum(axis=1)
    cost = w.diff().abs().sum(axis=1) * FEE
    return (gross - cost).iloc[60:]
def trendbook():
    w = leg.div(leg.abs().sum(axis=1), axis=0).shift(1)          # gross 1, equal weight
    return ((w * R).sum(axis=1) - w.diff().abs().sum(axis=1) * FEE).iloc[60:]
sh = lambda x: x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0
tb = trendbook()
res = {"A plain momentum": book(picks()), "B agree with trend leg": book(picks(leg)), "C agree with trend 10/40": book(picks(t1040))}
mid = tb.index[len(tb) // 2]
print(f"\n{len(names)} coins, {tb.index[0].date()} -> {tb.index[-1].date()}\n")
print(f"  {'':<26}{'Sharpe':>7}{'H1':>7}{'H2':>7}{'%/yr':>8}{'worst DD':>9}{'corr trend':>11}{'book w/ trend':>14}{'net long':>9}")
for k, r in res.items():
    eq = (1 + r).cumprod(); dd = (eq / eq.cummax() - 1).min()
    a = r / r.std(); b = tb / tb.std(); comb = (a + b) / 2
    w = (picks(leg if k.startswith("B") else t1040 if k.startswith("C") else None).rolling(7, min_periods=1).sum() / 7).sum(axis=1)
    print(f"  {k:<26}{sh(r):7.2f}{sh(r[r.index<mid]):7.2f}{sh(r[r.index>=mid]):7.2f}{r.mean()*365*100:+8.1f}{dd*100:8.1f}%"
          f"{r.corr(tb):11.2f}{sh(comb):14.2f}{w.mean():+9.2f}")
print(f"  {'trend leg alone':<26}{sh(tb):7.2f}{sh(tb[tb.index<mid]):7.2f}{sh(tb[tb.index>=mid]):7.2f}")
