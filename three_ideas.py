#!/usr/bin/env python3
"""three_ideas.py -- Dante's three asks (2 Dec 2026), rules fixed before the first run. Top 30, 2023-26.
 1 LOW R:R  each day, side = Supertrend(10,3)+structure signal at the previous daily close (skip if flat).
            Enter at the day's first 1h open; stop 1 x ATR14 (daily, to t-1); target k x ATR, k = 0.5/1/2;
            walk 1h bars, stop wins if both are hit in one bar; max 5 days then exit at the close.
            Result in R after 0.17% round trip. Control = average of the long AND short result on the
            same entries (= a coin-flip side, exactly). 3 cells -> pass needs excess t > 2.2, both halves > 0.
 2 REBALANCE  trend 10/40 and ST+structure legs, equal vol, gross 1, 0.085%/side; target weights
            recomputed every 1 / 3 / 7 days, held in between. Adopt slower only if Sharpe >= daily in both halves.
 3 REBAL PREMIUM 10 most liquid coins with data from the start, equal weight, long only. Buy & hold vs
            rebalance to equal every 7 / 30 days (0.085%/side). Premium = rebalanced minus buy & hold;
            pass needs it > 0 in both halves. Survivorship: today's top coins (flatters long-only)."""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, hist_test as HT, level_bos as LB
FEE, RT = 0.00085, 0.0017
def structure(h, l, c):
    sh, sl = LB.swings(h, l); st = np.full(len(c), np.nan); s = np.nan
    for t in range(1, len(c)):
        if np.isfinite(sh[t - 1]) and c[t] > sh[t - 1]: s = 1.0
        elif np.isfinite(sl[t - 1]) and c[t] < sl[t - 1]: s = -1.0
        st[t] = s
    return st
def sh(x, p=365):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return x.mean() / x.std() * math.sqrt(p) if len(x) > 2 and x.std() > 0 else 0.0
coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
hourly, daily = {}, {}
for coin in coins:
    b = EA.load_bars(coin, 1)
    if b is None: continue
    d = b.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(d) > 300: hourly[coin], daily[coin] = b, d
def filt(d):
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    st = HT.supertrend_dir(h, l, c)
    return np.where(np.isfinite(st) & np.isfinite(ms := structure(h, l, c)), np.where(st == ms, st, 0.0), np.nan)

# ---------------- 1 low R:R -------------------------------------------------------------------------
print("\n  1) LOW R:R -- trend-side daily entries, 1 ATR stop, fixed target, resolved on 1h bars\n")
KS = (0.5, 1.0, 2.0); rows = {k: [] for k in KS}
for coin, d in daily.items():
    b = hourly[coin]; H1, L1, C1 = (b[k].to_numpy(float) for k in ("high", "low", "close")); O1 = b.open.to_numpy(float)
    hidx = b.index; sig = filt(d)
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]; tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    starts = hidx.searchsorted(d.index)
    for t in range(60, len(d)):
        s = sig[t - 1]; a = atr[t - 1]
        if not (np.isfinite(s) and s != 0 and np.isfinite(a) and a > 0): continue
        i0 = starts[t]
        if i0 >= len(hidx) or hidx[i0].normalize() != d.index[t]: continue
        e = O1[i0]; i1 = min(i0 + 120, len(C1)); hh, ll = H1[i0:i1], L1[i0:i1]
        fee_r = RT * e / a
        for k in KS:
            res = []
            for side in (1, -1):
                stop = e - side * a; tgt = e + side * k * a
                hs = np.flatnonzero((ll <= stop) if side > 0 else (hh >= stop))
                ht = np.flatnonzero((hh >= tgt) if side > 0 else (ll <= tgt))
                fs = hs[0] if len(hs) else 10**9; ft = ht[0] if len(ht) else 10**9
                if fs == 10**9 and ft == 10**9: r = side * (C1[i1 - 1] - e) / a
                elif fs <= ft: r = -1.0
                else: r = k
                res.append(r - fee_r)
            rl, rs = res
            rows[k].append((d.index[t], coin, rl if s > 0 else rs, (rl + rs) / 2))
for k in KS:
    df = pd.DataFrame(rows[k], columns=["ts", "coin", "r", "ctrl"]); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.sort_values().iloc[len(df) // 2]
    h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    win = (df.r > 0).mean()
    ok = t > 2.2 and h1 > 0 and h2 > 0
    print(f"  target {k:>3}R  {len(df):6d} trades  win {win*100:3.0f}%  avg {df.r.mean():+.3f}R  coin-flip {df.ctrl.mean():+.3f}R"
          f"  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  {'PASS' if ok else 'REJECT'}")

# ---------------- 2 rebalance frequency ---------------------------------------------------------------
idx = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in daily.values()])))
M = lambda f: pd.DataFrame({k: v[f] for k, v in daily.items()}).reindex(idx).to_numpy(float, copy=True)
C = M("close"); T, N = C.shape; R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1
SIGS = {"trend 10/40": np.where(np.isfinite(s := pd.DataFrame(C).rolling(10).mean().to_numpy() - pd.DataFrame(C).rolling(40).mean().to_numpy()), np.sign(s), np.nan),
        "ST + structure": np.column_stack([pd.Series(filt(d), index=d.index).reindex(idx).to_numpy() for d in daily.values()])}
vol = pd.DataFrame(R).rolling(20).std().to_numpy()
def book(sig, k):
    out, w, turn = np.zeros(T), np.zeros(N), 0.0
    for t in range(HT.WARMUP, T):
        nw = w
        if (t - HT.WARMUP) % k == 0:
            s, v = sig[t - 1], vol[t - 1]; ok = np.isfinite(s) & np.isfinite(v) & (v > 0) & np.isfinite(C[t])
            nw = np.zeros(N)
            if ok.sum() >= 5:
                raw = np.where(ok, s / np.where(ok, v, 1), 0.0); g = np.abs(raw).sum(); nw = raw / g if g > 0 else nw
        else:
            nw = np.where(np.isfinite(C[t]), w, 0.0)
        out[t] = np.sum(nw * np.nan_to_num(R[t])) - np.abs(nw - w).sum() * FEE; turn += np.abs(nw - w).sum(); w = nw
    return out[HT.WARMUP:], turn / ((T - HT.WARMUP) / 365)
print("\n  2) REBALANCE FREQUENCY -- same signals, weights refreshed every k days\n")
for name, sig in SIGS.items():
    base = None
    for k in (1, 3, 7):
        x, turn = book(sig, k); hf = len(x) // 2; s1, s2 = sh(x[:hf]), sh(x[hf:])
        if base is None: base = (s1, s2)
        ok = k == 1 or (s1 >= base[0] and s2 >= base[1])
        print(f"  {name:<15} every {k} day{'s' if k > 1 else ' '}  Sharpe {sh(x):5.2f}  halves {s1:5.2f} / {s2:5.2f}  {x.mean()*365*100:+6.1f}%/yr"
              f"  turnover {turn:5.0f}x/yr  fees {turn*FEE*100:4.1f}%/yr" + ("" if k == 1 else f"  {'ADOPT' if ok else 'keep daily'}"))

# ---------------- 3 rebalancing premium -------------------------------------------------------------
print("\n  3) REBALANCING PREMIUM -- 10 coins, equal weight, long only\n")
full = [j for j in range(N) if np.isfinite(C[HT.WARMUP:, j]).all()][:10]
names = [list(daily)[j] for j in full]; RR = np.nan_to_num(R[HT.WARMUP:, full]); n = len(full)
def hold(k):
    w = np.full(n, 1 / n); out = []
    for t in range(len(RR)):
        g = w * (1 + RR[t]); tot = g.sum(); r = tot - 1; w = g / tot
        if k and (t + 1) % k == 0: r -= np.abs(w - 1 / n).sum() * FEE * tot; w = np.full(n, 1 / n)
        out.append(r)
    return np.array(out)
dates = idx[HT.WARMUP:]; bh = hold(0); hf = len(bh) // 2
print(f"  coins: {', '.join(names)}   {dates[0].date()} -> {dates[-1].date()}")
for lab, x in (("buy and hold", bh), ("rebalance weekly", hold(7)), ("rebalance monthly", hold(30))):
    eq = np.cumprod(1 + x); dd = (eq / np.maximum.accumulate(eq) - 1).min(); cg = eq[-1] ** (365 / len(x)) - 1
    p = x - bh; ok = p[:hf].mean() > 0 and p[hf:].mean() > 0
    print(f"  {lab:<18} {cg*100:+6.1f}%/yr  Sharpe {sh(x):5.2f}  worst DD {dd*100:5.1f}%"
          + ("" if lab == "buy and hold" else f"  premium {p.mean()*365*100:+5.1f}%/yr (halves {p[:hf].mean()*365*100:+.1f}% / {p[hf:].mean()*365*100:+.1f}%)  {'PASS' if ok else 'REJECT'}"))
