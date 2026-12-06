#!/usr/bin/env python3
"""prop_fit.py -- can the combined book pass a prop account? (6 Dec 2026)
  book     NEW book daily returns from book_combined.py (3-rule trend leg + carry + momentum), 2023-26
  planning returns halved (mean halved, volatility kept), as everywhere else
  levels   book scaled to 4% / 6% / 8% / 10% / 15% yearly volatility
  shown    worst day; worst drawdown (backtest and planning)
  sim      20,000 bootstrapped paths (10-day blocks of the PLANNING returns): chance of reaching the profit target
           before breaching (daily loss <= -5% OR drawdown from the start/peak >= limit), within 30 days / 1 year"""
import math, warnings, contextlib, io, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import book_combined as B
trend3 = B.S[["trend 10/40", "Supertrend+structure", "Turtle S2"]].mean(axis=1); trend3 *= B.S["trend 10/40"].std() / trend3.std()
book = pd.concat([trend3, B.S.carry, B.S.momentum], axis=1).mean(axis=1).to_numpy()
plan = book - book.mean() / 2; rg = np.random.default_rng(7)
def sim(x, target, dd_lim, days, trailing, n=20000):
    T = len(x); ok = 0; bust = 0
    for _ in range(n):
        path = np.concatenate([x[s:s + 10] for s in rg.integers(0, T - 10, days // 10 + 1)])[:days]
        eq, peak = 1.0, 1.0; res = 0
        for r in path:
            if r <= -0.05: res = -1; break
            eq *= 1 + r; peak = max(peak, eq)
            if (eq / peak - 1 if trailing else eq - 1) <= -dd_lim: res = -1; break
            if eq - 1 >= target: res = 1; break
        ok += res == 1; bust += res == -1
    return ok / n, bust / n
print("\n  Combined book vs prop rules (5% daily loss; 10% or 8% max drawdown)\n")
print(f"  {'yearly vol':>10} {'worst day':>10} {'DD backtest':>12} {'DD planning':>12} {'planning %/yr':>14}")
base = book.std() * math.sqrt(365)
for v in (0.04, 0.06, 0.08, 0.10, 0.15):
    k = v / base; b, p = book * k, plan * k
    dd = lambda x: ((1 + pd.Series(x)).cumprod() / (1 + pd.Series(x)).cumprod().cummax() - 1).min()
    print(f"  {v*100:>9.0f}% {b.min()*100:>9.2f}% {dd(b)*100:>11.1f}% {dd(p)*100:>11.1f}% {p.mean()*36500:>13.1f}%")
print("\n  Chance of hitting the target BEFORE breaching (planning returns, 20,000 simulated paths):")
for target, dd_lim, trailing, lab in ((0.08, 0.10, False, "target +8%, max loss 10% from start"), (0.10, 0.08, True, "target +10%, 8% trailing drawdown"),
                                      (0.05, 0.08, True, "target +5%, 8% trailing drawdown")):
    print(f"\n  {lab}")
    for v in (0.06, 0.08, 0.10, 0.15):
        x = plan * v / base
        a30, b30 = sim(x, target, dd_lim, 30, trailing); a1, b1 = sim(x, target, dd_lim, 365, trailing)
        print(f"    {v*100:>3.0f}% vol:  within 30 days pass {a30*100:4.0f}% / bust {b30*100:4.0f}%    within 1 year pass {a1*100:4.0f}% / bust {b1*100:4.0f}%")
