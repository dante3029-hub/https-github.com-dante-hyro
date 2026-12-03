#!/usr/bin/env python3
"""turtle.py -- Turtle trading (Donchian breakout), fixed before running.
  System 2 (primary): long on a close above the prior 55-day high, short below the prior 55-day low;
           exit on a close below the prior 20-day low (long) / above the 20-day high (short), or a close
           more than 2 x N (ATR20) against the entry close. Flat until the next breakout.
  System 1 (secondary): 20-day breakout, 10-day exit, same 2N stop (no 'skip after winner' filter).
  book     signal at the close of t-1, held over t; equal volatility (20d), gross 1, 0.085%/side
           (hist_test.vol_book, same engine as the trend legs)
  control  each coin's position series circularly shifted (40 seeds)
  verdict  System 2: excess over control > 0 in both halves, monthly t > 2. Also reported:
           correlation with trend 10/40 (if ~0.9 it adds nothing to the book even if it passes)
  python3 turtle.py         top 30, 2023-26        python3 turtle.py --hist   Binance 2020-23 (server)"""
import sys, zlib, math, numpy as np, pandas as pd
import hist_test as HT
def positions(H, L, C, entry, exitn):
    T = len(C); pos = np.full(T, np.nan)
    hi_e = pd.Series(H).rolling(entry).max().shift(1).to_numpy(); lo_e = pd.Series(L).rolling(entry).min().shift(1).to_numpy()
    hi_x = pd.Series(H).rolling(exitn).max().shift(1).to_numpy(); lo_x = pd.Series(L).rolling(exitn).min().shift(1).to_numpy()
    pc = np.r_[np.nan, C[:-1]]; tr = np.fmax(H - L, np.fmax(abs(H - pc), abs(L - pc)))
    N = pd.Series(tr).rolling(20).mean().to_numpy()
    p, e_px, e_n = 0.0, np.nan, np.nan
    for t in range(T):
        if not (np.isfinite(C[t]) and np.isfinite(hi_e[t]) and np.isfinite(N[t])):
            continue
        if p > 0 and (C[t] < lo_x[t] or C[t] < e_px - 2 * e_n): p = 0.0
        elif p < 0 and (C[t] > hi_x[t] or C[t] > e_px + 2 * e_n): p = 0.0
        if p == 0:
            if C[t] > hi_e[t]: p, e_px, e_n = 1.0, C[t], N[t]
            elif C[t] < lo_e[t]: p, e_px, e_n = -1.0, C[t], N[t]
        pos[t] = p
    return pos
def evaluate(dates, H, L, C, R, split, per=365):
    T, N_ = C.shape; FN = np.zeros((T, N_))
    s10 = pd.DataFrame(C).rolling(10).mean().to_numpy(); s40 = pd.DataFrame(C).rolling(40).mean().to_numpy()
    trend = HT.vol_book(np.where(np.isfinite(s40), np.sign(s10 - s40), np.nan), C, R, FN)[HT.WARMUP:]
    print(f"\n  Turtle trading, {N_} coins, {dates[HT.WARMUP].date()} -> {dates[-1].date()}\n")
    for name, e, x, primary in (("System 2 (55/20)", 55, 20, True), ("System 1 (20/10)", 20, 10, False)):
        sig = np.column_stack([positions(H[:, j], L[:, j], C[:, j], e, x) for j in range(N_)])
        real = HT.vol_book(sig, C, R, FN)
        ctrl = np.mean([HT.vol_book(HT.shifted(sig, zlib.crc32(f"turtle{name}{s}".encode())), C, R, FN) for s in range(40)], axis=0)
        r, exc, d = real[HT.WARMUP:], (real - ctrl)[HT.WARMUP:], dates[HT.WARMUP:]
        m = pd.Series(exc, index=d).resample("ME").sum(); m = m[m != 0]; t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
        sp = split if split is not None else d[len(d) // 2]
        shp = lambda x: x.mean() / x.std() * math.sqrt(per) if x.std() > 0 else 0.0
        h1, h2 = shp(exc[d < sp]), shp(exc[d >= sp]); eq = np.cumprod(1 + r)
        ok = h1 > 0 and h2 > 0 and t > 2
        flat = np.nanmean(sig[HT.WARMUP:] == 0) * 100
        print(f"  {name:<17} Sharpe {shp(r):5.2f}  {r.mean()*per*100:+6.1f}%/yr  worst DD {(eq/np.maximum.accumulate(eq)-1).min()*100:6.1f}%"
              f"  excess halves {h1:5.2f} / {h2:5.2f}  t {t:+.2f} ({int((m>0).sum())}/{len(m)} mo)  flat {flat:.0f}%"
              f"  corr w/ trend 10/40 {np.corrcoef(r, trend)[0,1]:.2f}" + (f"   VERDICT: {'PASS' if ok else 'REJECT'}" if primary else ""))
    print(f"  (trend 10/40 on the same coins: Sharpe {trend.mean()/trend.std()*math.sqrt(per):.2f})")
if __name__ == "__main__":
    if "--hist" in sys.argv:
        px, fn = HT.download(); P = HT.panels(px, fn)
        evaluate(P["dates"], P["H"], P["L"], P["PX"], P["R"], HT.SPLIT)
    else:
        import event_audit as EA, short_risk as SR, fvg_revisit as FV
        cols = {}
        for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
            d = EA.load_bars(coin, 1).resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
            if len(d) > 300: cols[coin] = d
        idx = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in cols.values()])))
        M = lambda f: pd.DataFrame({k: v[f] for k, v in cols.items()}).reindex(idx).to_numpy(float, copy=True)
        H, L, C = M("high"), M("low"), M("close"); R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1
        evaluate(idx, H, L, C, R, None)
