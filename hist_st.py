#!/usr/bin/env python3
"""hist_st.py -- Supertrend 10/3 + structure filter, DAILY, on Binance 2020-23 (never seen).
Rules identical to st_structure.py (1D cell), chosen before this run. Uses the files
hist_test.py already downloaded to ~/binance_hist (re-downloads anything missing).
  python3 hist_st.py      (needs hist_test.py beside it)
Verdict: filtered excess over its shifted control > 0 in BOTH halves, monthly t > 2,
and Sharpe above plain Supertrend."""
import math, zlib, numpy as np, pandas as pd
import hist_test as HT
def swings(h, l, k=3):
    n = len(h); sh = np.full(n, np.nan); sl = np.full(n, np.nan); ph, pl = {}, {}
    for i in range(k, n - k):
        wh, wl = h[i - k:i + k + 1], l[i - k:i + k + 1]
        if np.all(np.isfinite(wh)) and h[i] == wh.max(): ph.setdefault(i + k, h[i])
        if np.all(np.isfinite(wl)) and l[i] == wl.min(): pl.setdefault(i + k, l[i])
    a = b = np.nan
    for t in range(n):
        a = ph.get(t, a); b = pl.get(t, b); sh[t], sl[t] = a, b
    return sh, sl
def structure(h, l, c):
    sh, sl = swings(h, l); st = np.full(len(c), np.nan); s = np.nan
    for t in range(1, len(c)):
        if np.isfinite(c[t]):
            if np.isfinite(sh[t - 1]) and c[t] > sh[t - 1]: s = 1.0
            elif np.isfinite(sl[t - 1]) and c[t] < sl[t - 1]: s = -1.0
        st[t] = s
    return st
def main():
    px, fn = HT.download()
    P = HT.panels(px, fn); C, H, L, R, FN, dates = P["PX"], P["H"], P["L"], P["R"], P["FN"], P["dates"]
    N = C.shape[1]
    st = np.column_stack([HT.supertrend_dir(H[:, j], L[:, j], C[:, j]) for j in range(N)])
    ms = np.column_stack([structure(H[:, j], L[:, j], C[:, j]) for j in range(N)])
    filt = np.where(np.isfinite(st) & np.isfinite(ms), np.where(st == ms, st, 0.0), np.nan)
    print(f"\n  Supertrend 10/3 + structure filter, daily, {N} coins, {dates[0].date()} -> {dates[-1].date()}\n")
    out = {}
    for name, sig in (("plain Supertrend", st), ("Supertrend + structure filter", filt)):
        real = HT.vol_book(sig, C, R, FN)
        ctrl = np.mean([HT.vol_book(HT.shifted(sig, zlib.crc32(f"h{name}{s}".encode())), C, R, FN) for s in range(40)], axis=0)
        m0 = dates >= dates[HT.WARMUP]; exc = real - ctrl
        sh = lambda x: x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0
        h1, h2 = m0 & (dates < HT.SPLIT), m0 & (dates >= HT.SPLIT)
        s = pd.Series(exc[m0], index=dates[m0]).resample("ME").sum(); s = s[s != 0]
        t = s.mean() / (s.std(ddof=1) / math.sqrt(len(s)))
        out[name] = (sh(real[m0]), sh(exc[h1]), sh(exc[h2]), t)
        print(f"  {name:<30} Sharpe {out[name][0]:5.2f}  {real[m0].mean()*365*100:+6.1f}%/yr"
              f"  excess H1 {out[name][1]:5.2f}  H2 {out[name][2]:5.2f}  t {t:+.2f} ({int((s>0).sum())}/{len(s)} mo)")
    f, p = out["Supertrend + structure filter"], out["plain Supertrend"]
    print(f"\n  verdict: {'PASS' if (f[1] > 0 and f[2] > 0 and f[3] > 2 and f[0] > p[0]) else 'REJECT'}")
if __name__ == "__main__":
    main()
