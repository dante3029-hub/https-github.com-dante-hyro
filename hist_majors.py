#!/usr/bin/env python3
"""hist_majors.py -- the majors rebalance on Binance 2020-23 (never seen). Fixed before running.
  basket   top 4 by market cap in Jan 2020, ex-stablecoins and BSV (not on Binance): BTC, ETH, XRP, BCH
  rules    as majors_rebal.py: hold vs rebalance to equal every 7 / 30 days, 0.085% per side
  pass     premium (rebalanced minus hold) > 0 in both halves (split 2021-07-01), weekly AND monthly
  python3 hist_majors.py   (server; needs hist_test.py beside it, uses the cached download)"""
import math, numpy as np, pandas as pd
import hist_test as HT
COLS = ["BTC", "ETH", "XRP", "BCH"]
def run(px, k):
    R = px.pct_change().fillna(0).to_numpy(); n = px.shape[1]; w = np.full(n, 1 / n); out = []
    for t in range(len(R)):
        g = w * (1 + R[t]); tot = g.sum(); r = tot - 1; w = g / tot
        if k and t and t % k == 0: r -= np.abs(w - 1 / n).sum() * 0.00085 * tot; w = np.full(n, 1 / n)
        out.append(r)
    return pd.Series(out, index=px.index)
def main():
    px_all, fn = HT.download(); P = HT.panels(px_all, fn)
    missing = [c for c in COLS if c not in P["coins"]]
    if missing: print(f"  missing from the download: {missing}"); return 1
    px = pd.DataFrame({c: P["PX"][:, P["coins"].index(c)] for c in COLS}, index=P["dates"]).dropna()
    print(f"\n  Majors rebalance (BTC ETH XRP BCH), {px.index[0].date()} -> {px.index[-1].date()}\n")
    bh = run(px, 0); ok = True
    for k, name in ((0, "hold"), (7, "rebalance weekly"), (30, "rebalance monthly")):
        x = run(px, k) if k else bh; eq = (1 + x).cumprod(); cg = eq.iloc[-1] ** (365 / len(x)) - 1
        dd = (eq / eq.cummax() - 1).min(); s = x.mean() / x.std() * math.sqrt(365)
        line = f"    {name:<18}{cg*100:+7.1f}%/yr  Sharpe {s:4.2f}  worst DD {dd*100:5.1f}%"
        if k:
            p = x - bh; h1, h2 = p[p.index < HT.SPLIT].mean() * 36500, p[p.index >= HT.SPLIT].mean() * 36500
            ok &= h1 > 0 and h2 > 0; y = p.groupby(p.index.year).sum() * 100
            line += f"  premium {p.mean()*36500:+5.1f}%/yr (halves {h1:+.1f}% / {h2:+.1f}%)\n      by year: " + "  ".join(f"{a}: {b:+.1f}%" for a, b in y.items())
        print(line)
    print(f"\n  VERDICT: {'PASS' if ok else 'REJECT'}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
