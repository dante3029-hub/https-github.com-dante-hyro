#!/usr/bin/env python3
"""majors_rebal.py -- rebalancing the crypto majors (Dante, 3 Dec 2026). Fixed before running.
  A  BTC / ETH 50/50          B  top 4 by market cap in Mar 2023 ex-stablecoins: BTC, ETH, BNB, XRP
  BTC price = ETHUSDT close / ETHBTC close (daily, from 1h files)
  hold vs rebalance to equal every 7 / 30 days; 0.085% per side on traded dollars
  pass: rebalanced minus hold > 0 in both halves"""
import math, numpy as np, pandas as pd, event_audit as EA
def daily(path=None, coin=None):
    if coin: b = EA.load_bars(coin, 1)
    else:
        b = pd.read_csv(path, usecols=["open_time", "close"]); b["ts"] = pd.to_datetime(b.open_time, unit="ms"); b = b.set_index("ts")
    return b.close.astype(float).resample("1D").last()
eth = daily(coin="ETH"); btc = (eth / daily("btc_pairs/ETHBTC_1h.csv")).rename("BTC")
px = pd.concat({"BTC": btc, "ETH": eth, "BNB": daily(coin="BNB"), "XRP": daily(coin="XRP")}, axis=1).dropna()
print(f"\n  Majors rebalancing, {px.index[0].date()} -> {px.index[-1].date()}  (BTC check: first {px.BTC.iloc[0]:,.0f}, last {px.BTC.iloc[-1]:,.0f})\n")
def run(cols, k):
    R = px[cols].pct_change().fillna(0).to_numpy(); n = len(cols); w = np.full(n, 1 / n); out = []
    for t in range(len(R)):
        g = w * (1 + R[t]); tot = g.sum(); r = tot - 1; w = g / tot
        if k and t and t % k == 0: r -= np.abs(w - 1 / n).sum() * 0.00085 * tot; w = np.full(n, 1 / n)
        out.append(r)
    return pd.Series(out, index=px.index)
mid = px.index[len(px) // 2]
for cols, lab in ((["BTC", "ETH"], "A  BTC/ETH 50/50"), (["BTC", "ETH", "BNB", "XRP"], "B  BTC ETH BNB XRP")):
    print(f"  {lab}"); bh = run(cols, 0)
    for k, name in ((0, "hold"), (7, "rebalance weekly"), (30, "rebalance monthly")):
        x = run(cols, k) if k else bh; eq = (1 + x).cumprod(); cg = eq.iloc[-1] ** (365 / len(x)) - 1
        dd = (eq / eq.cummax() - 1).min(); s = x.mean() / x.std() * math.sqrt(365); line = f"    {name:<18}{cg*100:+7.1f}%/yr  Sharpe {s:4.2f}  worst DD {dd*100:5.1f}%"
        if k:
            p = x - bh; h1, h2 = p[p.index < mid].mean() * 36500, p[p.index >= mid].mean() * 36500
            line += f"  premium {p.mean()*36500:+5.1f}%/yr (halves {h1:+.1f}% / {h2:+.1f}%)  {'PASS' if h1 > 0 and h2 > 0 else 'REJECT'}"
        print(line)
    print()
for c in ("ETH", "BNB", "XRP"):
    r = px[c] / px.BTC; print(f"  {c}/BTC: start {r.iloc[0]:.5f}  end {r.iloc[-1]:.5f}  ({(r.iloc[-1]/r.iloc[0]-1)*100:+.0f}% vs BTC)")
cols = ["BTC", "ETH", "BNB", "XRP"]; bh = run(cols, 0)
for k in (7, 30):
    p = run(cols, k) - bh; y = p.groupby(p.index.year).sum() * 100
    ex = p[(p.index < "2024-11-01") | (p.index >= "2025-02-01")]
    print(f"  B every {k:>2} days, premium by year: " + "  ".join(f"{a}: {b:+.1f}%" for a, b in y.items())
          + f"   | without Nov 2024-Jan 2025 (XRP spike): {ex.mean()*36500:+.1f}%/yr")
