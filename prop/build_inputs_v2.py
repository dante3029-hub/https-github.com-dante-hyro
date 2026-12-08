#!/usr/bin/env python3
"""prop/build_inputs_v2.py -- daily returns of the verified book for the combined Sharpe + eval sim (8 Dec 2026).
Legs: trend3, carry, momentum (as book_combined.py) + Dante's verified 4h Supertrend system (no chop filter,
marked to market at each 4h close, 1% risk per trade, the 25 liquid coins). The 12h sleeve is dropped
(rejected on 2019-23). Output: results/eval_inputs_v2.csv"""
import os, sys, contextlib, io
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import event_short_hist as EV, dante_st_system as D
with contextlib.redirect_stdout(io.StringIO()):
    import book_combined as B
EV.chop = lambda h, l, c, n=14: np.zeros(len(c))          # verified system has no choppiness filter
bars, raw = D.load("4h")
a, b = pd.Timestamp("2023-01-01"), pd.Timestamp(max(d.index[-1] for d in bars.values()))
EV.FEE = 0.00085                                          # our usual taker + slippage per side
st = EV.book_pnl(bars, a, b)
S = B.S
df = pd.concat({"trend3": S[["trend 10/40", "Supertrend+structure", "Turtle S2"]].mean(axis=1),
                "carry": S.carry, "momentum": S.momentum, "dante4h": st}, axis=1).dropna()
df = df[df.index >= "2023-03-01"]
df.to_csv("results/eval_inputs_v2.csv")
sh = lambda x: x.mean() / x.std() * np.sqrt(365)
print(df.index[0].date(), "->", df.index[-1].date(), len(df), "days")
print("Sharpe:", {c: round(sh(df[c]), 2) for c in df})
print("dante4h: %.1f%% a year at 1%% risk per trade, worst DD %.1f%%" % (df.dante4h.mean() * 365 * 100, ((df.dante4h.cumsum()) - df.dante4h.cumsum().cummax()).min() * 100))
print("corr:\n", df.corr().round(2))
z = df / df.std(); p = z.mean(axis=1)
mid = len(p) // 2
print(f"\nCOMBINED (equal risk, 4 legs): Sharpe {sh(p):.2f}  halves {sh(p.iloc[:mid]):.2f} / {sh(p.iloc[mid:]):.2f}")
p3 = (df[['trend3','carry','momentum']] / df[['trend3','carry','momentum']].std()).mean(axis=1)
print(f"old book (3 legs, no dante4h): Sharpe {sh(p3):.2f}")
print("by year:", {int(y): round(sh(g), 2) for y, g in p.groupby(p.index.year)})
