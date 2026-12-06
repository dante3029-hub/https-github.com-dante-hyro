#!/usr/bin/env python3
"""prop/build_inputs.py -- daily returns of the legs the eval bot trades, saved for prop/sim_eval.py.
  trend3, carry, momentum : exactly as book_combined.py builds them (top 30, daily, 2023-26)
  st12h                   : 12h Supertrend + structure, engulfing/swing exit (ms_exits E2)
Output results/eval_inputs.csv (one column per leg, daily)."""
import contextlib, io, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
with contextlib.redirect_stdout(io.StringIO()):
    import book_combined as B
import ms_lab as M, ms_exits as X
S = B.S
trend3 = S[["trend 10/40", "Supertrend+structure", "Turtle S2"]].mean(axis=1)
bars = M.load("12h")
st12, _, _ = X.evaluate(bars, "E2", np.random.default_rng(12))
df = pd.concat({"trend3": trend3, "carry": S.carry, "momentum": S.momentum, "st12h": st12}, axis=1).dropna()
df.to_csv("results/eval_inputs.csv")
sh = lambda x: x.mean() / x.std() * np.sqrt(365)
print(df.index[0].date(), "->", df.index[-1].date(), len(df), "days")
print("Sharpe:", {c: round(sh(df[c]), 2) for c in df})
print("corr:\n", df.corr().round(2))
