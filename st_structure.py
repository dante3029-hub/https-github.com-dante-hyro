#!/usr/bin/env python3
"""st_structure.py -- Supertrend 10/3 with a market-structure chop filter. Pre-registered, one run.
  bars     12h and 1D from 1h bars, top 30 coins, Feb 2023 - Sep 2026
  ST       hist_test.supertrend_dir (TradingView 10/3), same for every coin
  structure 3-bar swings, usable only once confirmed; close > latest confirmed swing high = bullish
           (BOS up), close < latest confirmed swing low = bearish (BOS down); a break against the
           current state is the CHoCH that flips it
  position long if ST up AND structure bullish; short if ST down AND bearish; else flat
           (signal from bar t-1's close, held over bar t); equal volatility (20 bars), gross 1
  costs    0.085% per side on turnover (funding not modelled)
  compare  plain ST (same engine); control = each coin's signal circularly shifted (40 seeds)
  verdict  filtered: excess over its control > 0 in both halves, monthly t > 2, AND Sharpe above plain ST"""
import zlib, math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, hist_test as HT, level_bos as LB
def structure(h, l, c):
    sh, sl = LB.swings(h, l); st = np.full(len(c), np.nan); s = np.nan
    for t in range(1, len(c)):
        if np.isfinite(sh[t - 1]) and c[t] > sh[t - 1]: s = 1.0
        elif np.isfinite(sl[t - 1]) and c[t] < sl[t - 1]: s = -1.0
        st[t] = s
    return st
def panel(rule, coins):
    cols = {}
    for coin in coins:
        d1 = EA.load_bars(coin, 1)
        if d1 is None: continue
        d = d1.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if len(d) > 300: cols[coin] = d
    idx = sorted(set().union(*[set(d.index) for d in cols.values()]))
    M = lambda f: pd.DataFrame({k: v[f] for k, v in cols.items()}).reindex(idx).to_numpy(float, copy=True)
    H, L, C = M("high"), M("low"), M("close")
    R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1
    return pd.DatetimeIndex(idx), H, L, C, R
def run(rule, per_year, coins, rg):
    dates, H, L, C, R = panel(rule, coins); T, N = C.shape; FN = np.zeros((T, N))
    st = np.column_stack([HT.supertrend_dir(H[:, j], L[:, j], C[:, j]) for j in range(N)])
    ms = np.column_stack([structure(H[:, j], L[:, j], C[:, j]) for j in range(N)])
    filt = np.where(np.isfinite(st) & np.isfinite(ms), np.where(st == ms, st, 0.0), np.nan)
    def stats(x):
        x = x[HT.WARMUP:]; return x.mean() / x.std() * math.sqrt(per_year) if x.std() > 0 else 0.0
    res = {}
    for name, sig in (("plain Supertrend", st), ("Supertrend + structure filter", filt)):
        real = HT.vol_book(sig, C, R, FN)
        ctrl = np.mean([HT.vol_book(HT.shifted(sig, zlib.crc32(f"{rule}{name}{s}".encode())), C, R, FN) for s in range(40)], axis=0)
        exc = (real - ctrl)[HT.WARMUP:]; d = dates[HT.WARMUP:]
        m = pd.Series(exc, index=d).resample("ME").sum(); m = m[m != 0]
        t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
        half = len(exc) // 2; sh = lambda x: x.mean() / x.std() * math.sqrt(per_year) if x.std() > 0 else 0
        flat = (sig[HT.WARMUP:] == 0).mean() if name.endswith("filter") else 0.0
        res[name] = (stats(real), sh(exc[:half]), sh(exc[half:]), t)
        dd = (np.cumprod(1 + real[HT.WARMUP:]) / np.maximum.accumulate(np.cumprod(1 + real[HT.WARMUP:])) - 1).min()
        print(f"  {rule:>3} {name:<30} Sharpe {res[name][0]:5.2f}  {real[HT.WARMUP:].mean()*per_year*100:+6.1f}%/yr  worst DD {dd*100:5.1f}%"
              f"  excess H1 {res[name][1]:5.2f} H2 {res[name][2]:5.2f}  t {t:+.2f}  ({int((m>0).sum())}/{len(m)} mo)"
              + (f"  flat {flat*100:.0f}% of the time" if flat else ""))
    f, p = res["Supertrend + structure filter"], res["plain Supertrend"]
    ok = f[1] > 0 and f[2] > 0 and f[3] > 2 and f[0] > p[0]
    print(f"      verdict ({rule}): {'PASS' if ok else 'REJECT'}\n")
rg = np.random.default_rng(zlib.crc32(b"st_structure"))
coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
print("\n  Supertrend 10/3 + market-structure chop filter (top 30 coins, 2023-26)\n")
run("12h", 730, coins, rg)
run("1D", 365, coins, rg)
