#!/usr/bin/env python3
"""atsa_ideas.py -- the 4 best distinct ideas from the 'AI Trading Strategy Agents' hunt (run 5 Dec 2026, 1,236
strategies, none passed its gate), re-coded by us and tested ONCE on every coin. Rules copied from its results DB.
  1 CALM UPTREND  long: close > SMA68 and stdev(ret,26) < stdev(ret,117); exit: close < SMA68 or
                  stdev(ret,26) > 1.377 x stdev(ret,117) or a close 6% below entry. Long only.
  2 DIP IN TREND  long: close > SMA200 and z20 < -2 (z20 = (close - SMA20) / stdev(close,20)); exit z20 > 0.
                  short: close < SMA200 and z20 > +2; exit z20 < 0.
  3 VOL SQUEEZE   long: stdev(ret,20)[t-1] < 0.7 x stdev(ret,60)[t-1] and close > max(close, 10)[t-1] and
                  close > SMA200; exit close < SMA10. Short = mirror (exit close > SMA10).
  4 ATR CHANNEL   long: close > EMA50 + 1 x ATR14; exit close < EMA50. Short: close < EMA50 - ATR14; exit > EMA50.
  book     signal at the close of t-1, held over t; equal volatility (20d), gross 1, 0.085%/side (hist_test.vol_book)
  control  each coin's position series circularly shifted (40 seeds); long-only idea 1 must ALSO beat an
           equal-volatility buy-and-hold book of the same coins
  verdict  4 cells: monthly t of the excess > 2.4, both halves > 0 (and idea 1 beats buy-and-hold in both halves)
  python3 atsa_ideas.py (top 30, 2023-26)   |   python3 atsa_ideas.py --hist (Binance 2020-23, server)"""
import sys, zlib, math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import hist_test as HT
def roll(x, n, f): return getattr(pd.Series(x).rolling(n), f)().to_numpy()
def positions(H, L, C, idea):
    T = len(C); pos = np.full(T, np.nan); r = np.r_[np.nan, C[1:] / C[:-1] - 1]
    sma = lambda n: roll(C, n, "mean"); sd = lambda x, n: roll(x, n, "std")
    if idea == 1:
        s68, a, b = sma(68), sd(r, 26), sd(r, 117); p, e = 0.0, np.nan
        for t in range(T):
            if not (np.isfinite(s68[t]) and np.isfinite(b[t]) and np.isfinite(C[t])): continue
            if p > 0 and (C[t] < s68[t] or a[t] > 1.377 * b[t] or C[t] < e * 0.94): p = 0.0
            elif p == 0 and C[t] > s68[t] and a[t] < b[t]: p, e = 1.0, C[t]
            pos[t] = p
        return pos
    if idea == 2:
        s200, s20, z = sma(200), sma(20), None; z = (C - s20) / sd(C, 20); p = 0.0
        for t in range(T):
            if not (np.isfinite(s200[t]) and np.isfinite(z[t])): continue
            if p > 0 and z[t] > 0: p = 0.0
            elif p < 0 and z[t] < 0: p = 0.0
            if p == 0:
                if C[t] > s200[t] and z[t] < -2: p = 1.0
                elif C[t] < s200[t] and z[t] > 2: p = -1.0
            pos[t] = p
        return pos
    if idea == 3:
        a, b = sd(r, 20), sd(r, 60); s200, s10 = sma(200), sma(10)
        hi, lo = roll(C, 10, "max"), roll(C, 10, "min"); p = 0.0
        for t in range(1, T):
            if not (np.isfinite(s200[t]) and np.isfinite(b[t - 1]) and np.isfinite(hi[t - 1])): continue
            if p > 0 and C[t] < s10[t]: p = 0.0
            elif p < 0 and C[t] > s10[t]: p = 0.0
            if p == 0 and a[t - 1] < 0.7 * b[t - 1]:
                if C[t] > hi[t - 1] and C[t] > s200[t]: p = 1.0
                elif C[t] < lo[t - 1] and C[t] < s200[t]: p = -1.0
            pos[t] = p
        return pos
    if idea == 4:
        ema = pd.Series(C).ewm(span=50, adjust=False).mean().to_numpy()
        pc = np.r_[np.nan, C[:-1]]; tr = np.fmax(H - L, np.fmax(abs(H - pc), abs(L - pc)))
        atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy(); p = 0.0
        for t in range(60, T):
            if not (np.isfinite(atr[t]) and np.isfinite(C[t])): continue
            if p > 0 and C[t] < ema[t]: p = 0.0
            elif p < 0 and C[t] > ema[t]: p = 0.0
            if p == 0:
                if C[t] > ema[t] + atr[t]: p = 1.0
                elif C[t] < ema[t] - atr[t]: p = -1.0
            pos[t] = p
        return pos
NAMES = {1: "calm-uptrend carry (long only)", 2: "dip in trend (SMA200, z20)", 3: "vol squeeze breakout", 4: "ATR channel breakout"}
def evaluate(dates, H, L, C, R, split, label):
    T, N = C.shape; FN = np.zeros((T, N)); W0 = HT.WARMUP
    shp = lambda x: x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0.0
    hold = HT.vol_book(np.where(np.isfinite(C), 1.0, np.nan), C, R, FN)
    print(f"\n  AI-hunt ideas re-tested on every coin -- {label}: {N} coins, {dates[W0].date()} -> {dates[-1].date()}\n")
    print(f"  {'buy-and-hold (equal vol)':<32} Sharpe {shp(hold[W0:]):5.2f}")
    sp = split if split is not None else dates[W0 + (T - W0) // 2]; d = dates[W0:]
    for k in (1, 2, 3, 4):
        sig = np.column_stack([positions(H[:, j], L[:, j], C[:, j], k) for j in range(N)])
        real = HT.vol_book(sig, C, R, FN)
        ctrl = np.mean([HT.vol_book(HT.shifted(sig, zlib.crc32(f"atsa{k}{s}".encode())), C, R, FN) for s in range(40)], axis=0)
        r, exc = real[W0:], (real - ctrl)[W0:]
        m = pd.Series(exc, index=d).resample("ME").sum(); m = m[m != 0]; t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
        h1, h2 = shp(exc[d < sp]), shp(exc[d >= sp]); eq = np.cumprod(1 + r); ok = t > 2.4 and h1 > 0 and h2 > 0
        extra = ""
        if k == 1:
            vh = (real - hold)[W0:]; b1, b2 = shp(vh[d < sp]), shp(vh[d >= sp]); ok &= b1 > 0 and b2 > 0
            extra = f"  vs holding: halves {b1:+.2f} / {b2:+.2f}"
        print(f"  {k} {NAMES[k]:<30} Sharpe {shp(r):5.2f}  {r.mean()*36500:+6.1f}%/yr  DD {(eq/np.maximum.accumulate(eq)-1).min()*100:5.0f}%"
              f"  excess halves {h1:+.2f} / {h2:+.2f}  t {t:+.2f} ({int((m>0).sum())}/{len(m)}){extra}  {'PASS' if ok else 'REJECT'}")
if __name__ == "__main__":
    if "--hist" in sys.argv:
        px, fn = HT.download(); P = HT.panels(px, fn)
        evaluate(P["dates"], P["H"], P["L"], P["PX"], P["R"], HT.SPLIT, "Binance 2020-23 (never seen by the hunt)")
    else:
        import event_audit as EA, short_risk as SR, fvg_revisit as FV
        cols = {}
        for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
            dd = EA.load_bars(coin, 1).resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
            if len(dd) > 300: cols[coin] = dd
        idx = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in cols.values()])))
        M = lambda f: pd.DataFrame({k: v[f] for k, v in cols.items()}).reindex(idx).to_numpy(float, copy=True)
        H, L, C = M("high"), M("low"), M("close"); R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1
        evaluate(idx, H, L, C, R, None, "top 30, 2023-26")
