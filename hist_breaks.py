#!/usr/bin/env python3
"""hist_breaks.py -- ChartPrime Break Res LONGS on daily bars, Binance 2020-23 (never seen), dead coins included.
Rules fixed from cp_breaks.py before this run; longs only (the side that looked good on 2023-26).
  levels  close pivots, 20 bars each side, confirmation-bar signed-volume filter (quote volume)
  long    low crosses over resistance + ATR(200) -> long next open; exit 10 days or a Break Sup; no stop
  costs   0.17% round trip;  control random long entries, same coin and holding length
  verdict avg > random, monthly t > 2, both halves (split 2021-07-01) > 0
  python3 hist_breaks.py      (needs hist_test.py beside it; uses the cached download)"""
import math, zlib, numpy as np, pandas as pd
import hist_test as HT
L, HOLD, RT = 20, 10, 0.0017
def signals(o, h, l, c, v):
    n = len(c); buy = True; vol = np.zeros(n)
    for i in range(n):
        if np.isfinite(c[i]) and np.isfinite(o[i]):
            if c[i] > o[i]: buy = True
            elif c[i] < o[i]: buy = False
        vol[i] = (v[i] if buy else -v[i]) if np.isfinite(v[i]) else 0.0
    pc = np.r_[np.nan, c[:-1]]; tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 200, adjust=False, ignore_na=True).mean().to_numpy()
    vhi = pd.Series(vol / 2.5).rolling(2).max().to_numpy(); vlo = pd.Series(vol / 2.5).rolling(2).min().to_numpy()
    sup = res = supB = resT = np.nan; out = []
    for t in range(2 * L + 1, n - 1):
        p = t - L; w = c[p - L:t + 1]
        if not np.all(np.isfinite(w)): continue
        if c[p] == w.min() and vol[t] > vhi[t]: sup = c[p]; supB = sup - atr[t]
        if c[p] == w.max() and vol[t] < vlo[t]: res = c[p]; resT = res + atr[t]
        if np.isfinite(resT) and l[t - 1] <= resT < l[t]: out.append((t + 1, 1))
        if np.isfinite(supB) and h[t - 1] >= supB > h[t]: out.append((t + 1, -1))
    return out
def main():
    px, fn = HT.download(); P = HT.panels(px, fn); dates = P["dates"]
    O, H, Lw, C, V = P["O"], P["H"], P["L"], P["PX"], P["QV"]; rows = []
    for j, coin in enumerate(P["coins"]):
        sig = sorted(signals(O[:, j], H[:, j], Lw[:, j], C[:, j], V[:, j])); i = 0
        while i < len(sig):
            eb, side = sig[i]; ex = min(eb + HOLD - 1, len(dates) - 1)
            nxt = [s for s in sig[i + 1:] if s[0] <= ex and s[1] == -side]
            if nxt: ex = nxt[0][0] - 1
            while ex > eb and not np.isfinite(C[ex, j]): ex -= 1      # delisted: last real close
            if side > 0 and ex > eb and np.isfinite(O[eb, j]):
                rows.append((dates[eb], coin, j, eb, ex, C[ex, j] / O[eb, j] - 1 - RT))
            i += 1
            while i < len(sig) and sig[i][0] <= ex: i += 1
    df = pd.DataFrame(rows, columns=["ts", "coin", "j", "eb", "ex", "r"]).sort_values("ts")
    rg = np.random.default_rng(zlib.crc32(b"hist_breaks")); ctrl = []
    for _ in range(40):
        acc = []
        for j, eb, ex in zip(df.j, df.eb, df.ex):
            ok = np.flatnonzero(np.isfinite(O[:, j]) & np.isfinite(C[:, j])); hgt = ex - eb
            ok = ok[(ok > 60) & (ok < len(dates) - hgt - 1)]
            if len(ok) == 0: continue
            s = int(rg.choice(ok))
            if np.isfinite(C[s + hgt, j]): acc.append(C[s + hgt, j] / O[s, j] - 1 - RT)
        ctrl.append(np.mean(acc))
    cm = float(np.mean(ctrl)); mon = df.groupby(df.ts.dt.to_period("M")).r.mean()
    t = mon.mean() / (mon.std(ddof=1) / math.sqrt(len(mon)))
    h1, h2 = df.r[df.ts < HT.SPLIT].mean(), df.r[df.ts >= HT.SPLIT].mean()
    ok = df.r.mean() > cm and t > 2 and h1 > 0 and h2 > 0
    top = df.nlargest(10, "r")
    print(f"\n  Break Res longs, daily, Binance {dates[0].date()} -> {dates[-1].date()}, {df.coin.nunique()} coins\n")
    print(f"  {len(df)} trades  win {(df.r>0).mean()*100:.0f}%  avg {df.r.mean()*100:+.2f}%  median {df.r.median()*100:+.2f}%  random {cm*100:+.2f}%")
    print(f"  monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)} months)  halves {h1*100:+.2f}% / {h2*100:+.2f}%  worst {df.r.min()*100:+.0f}%")
    print(f"  without the 10 best trades: avg {df.drop(top.index).r.mean()*100:+.2f}%")
    print("  by year: " + "  ".join(f"{y}: {g.r.mean()*100:+.1f}% ({len(g)})" for y, g in df.groupby(df.ts.dt.year)))
    print(f"\n  verdict: {'PASS' if ok else 'REJECT'}")
if __name__ == "__main__":
    main()
