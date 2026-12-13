"""dante_tf_all.py -- Dante's system with the NEW exit (no TP1, exit on main ST flip, line stop) on every timeframe.
Same coins, fees, random control as dante_st_system.py. Bar fixed before running: 7 timeframes tested, so a
timeframe counts only with excess t > 2.5, both halves > 0, avg R > 0. Also prints the fee cost per trade in R."""
import numpy as np, pandas as pd
import dante_st_system as D
import dante_exit_test as X          # provides the exit variants (and adds swings to prep)
D.simulate = X.VARIANTS["B no TP1, ST flip only"]
print()
for tf in ("1h", "2h", "4h", "6h", "8h", "12h", "1D"):
    bars, raw = D.load(tf)
    df = D.report(f"{tf} new exit", D.run(bars, raw, tf, np.random.default_rng(2026)), tmin=2.5)
    if df is not None:
        fee_r = (2 * D.SIDE_FEE / df.pct).median()
        print(f"        fees per trade ~{fee_r:.3f}R (median), avg R before fees ~{df.r.mean() + (2 * D.SIDE_FEE / df.pct).mean():+.3f}R", flush=True)
