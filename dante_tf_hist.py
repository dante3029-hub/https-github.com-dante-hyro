#!/usr/bin/env python3
"""
dante_tf_hist.py -- Dante's system with the NEW exit (no TP1, exit on main ST flip, line stop) on 8h, 12h and daily,
Binance 2019-23 (NEVER SEEN). Needs dante_st_hist.py and dante_exit_hist.py in the same folder.
Downloads Binance 8h / 12h / 1d klines into ~/binance_hist (cached).
PRE-REGISTERED (13 Dec 2026): 3 timeframes, so a timeframe passes with excess t > 2.3, both halves > 0, avg R > 0.
USAGE  python3 dante_tf_hist.py            python3 dante_tf_hist.py --selftest
"""
import sys
import numpy as np, pandas as pd
import dante_st_hist as D
import dante_exit_hist as X                    # adds swings to prep; provides the exit variants
D.simulate = X.VARIANTS["B no TP1, ST flip only"]

def main():
    for tf in ("8h", "12h", "1d"):
        if "--selftest" in sys.argv:
            idx = pd.date_range("2019-09-01", "2023-01-31", freq=tf.replace("d", "D")); base = {}
            for i in range(4):
                g = np.random.default_rng(i)
                base[f"C{i}"] = pd.DataFrame({"close": np.exp(g.normal(0, 0.02, len(idx)).cumsum()) * 100,
                                              "volume": g.lognormal(10, 0.5, len(idx))}, index=idx)
            bars = D.fake_world(base, 1)
        else:
            D.TF = tf
            print(f"\nLoading Binance {tf} 2019-23 ...", flush=True)
            bars = D.load()
        print(f"\n== {tf}, new exit, {len(bars)} coins, 2019-23 ==")
        df = D.report(f"{tf} new exit", D.run(bars, bars, tf, np.random.default_rng(2019)), tmin=2.3)
        if df is not None:
            g = df.groupby(df.ts.dt.year).r.agg(["count", "mean"])
            print("   by year:", {int(k): (int(v["count"]), round(float(v["mean"]), 3)) for k, v in g.iterrows()}, flush=True)

if __name__ == "__main__":
    main()
