#!/usr/bin/env python3
"""
dom_real_hist.py -- REAL TradingView BTC.D (CSV export) on Dante's verified 4h system (9 Dec 2026). SERVER script;
needs dante_st_hist.py, dom_bias_hist.py, dom_filter_hist.py in the same folder (reuses their cached 4h candles).

Input: the TradingView export of CRYPTOCAP:BTC.D, daily (columns time [unix s], open, high, low, close, ...).
BTC.D "rising", each from the last COMPLETED daily candle (usable live):
  EMA    close above its 20-day EMA
  SLOPE  10-day change above +0.5 x a normal 10-day move (60-day vol of daily changes x sqrt(10))
  MACD   MACD(12,26,9) line above its signal line
Also printed: how closely the Binance-price proxy used in earlier tests tracked the real BTC.D (daily changes).
PRE-REGISTERED (bars fixed 9 Dec, after seeing 2023-26 locally, before any 2019-23 result with real BTC.D):
  HABIT     skip alt longs when BTC.D is rising:  PASS only if, in BOTH periods, the skipped (rising) longs did worse
            than the kept (falling) longs with t > 1.5 AND lost money in total.
  OPPOSITE  only take alt longs when BTC.D is rising (idea from 2023-26): PASS only if in 2019-23 the rising-BTC.D
            longs beat the falling ones with t > 1.5 AND the falling ones lost money in total. 2019-23 decides it.
USAGE  python3 dom_real_hist.py --btcd ~/btcd.csv
"""
import argparse, math
from datetime import date
import numpy as np, pandas as pd
import dante_st_hist as H, dom_bias_hist as DB, dom_filter_hist as DF


def real_measures(path):
    b = pd.read_csv(path)
    if "time" not in b.columns or "close" not in b.columns:
        raise SystemExit("CSV must have 'time' and 'close' columns (TradingView 'Export chart data')")
    b.index = pd.to_datetime(pd.to_numeric(b.time), unit="s"); b = b.sort_index()
    c = pd.to_numeric(b.close, errors="coerce").dropna()
    ema = c > c.ewm(span=20, adjust=False).mean()
    band = 0.5 * c.diff().rolling(60, min_periods=40).std() * math.sqrt(10)
    slope = c.diff(10) > band
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd = m > m.ewm(span=9, adjust=False).mean()
    d = pd.DataFrame({"EMA": ema, "SLOPE": slope, "MACD": macd}).astype(float)
    d.iloc[:60] = np.nan
    d.index = d.index + pd.Timedelta("1D")                       # known after the day closes
    return d, c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--btcd", required=True); args = ap.parse_args()
    daily, c = real_measures(args.btcd)
    print(f"real BTC.D: {c.index[0].date()} -> {c.index[-1].date()}, {len(c)} days")
    rg = np.random.default_rng(66); res = {}
    for name, start, end, syms in (("2019-23 (never seen)", date(2019, 9, 1), date(2023, 1, 31), H.SYMBOLS),
                                   ("2023-26", date(2023, 1, 1), date(2026, 11, 30), DB.RECENT)):
        H.START, H.END, H.SYMBOLS, H.TF = start, end, syms, "4h"
        print(f"\nloading 4h candles for {name} ...", flush=True)
        bars = H.load()
        # proxy vs real: daily change of real BTC.D vs daily (BTC - equal-weight alts) log return
        Cd = pd.DataFrame({k: v.close for k, v in bars.items()}).resample("1D").last()
        lr = np.log(Cd).diff(); proxy = lr["BTC"] - lr.drop(columns=["BTC"]).mean(axis=1)
        real = c.diff().reindex(proxy.index)
        both = pd.concat([proxy, real], axis=1).dropna()
        wk = both.resample("W").sum()
        print(f"  proxy vs real BTC.D: daily correlation {both.corr().iloc[0, 1]:+.2f}, weekly {wk.corr().iloc[0, 1]:+.2f}")
        T = DB.run(bars, None, rg)
        vals = DF.asof(daily, T.ts + pd.Timedelta("4h"))
        for j, k in enumerate(daily.columns):
            T[k] = vals[:, j]
        L = T[T.side > 0].dropna(subset=list(daily.columns))
        print(f"== {name}: {len(L)} longs with BTC.D data, avg {L.r.mean():+.3f}R, total {L.r.sum():+.0f}R ==")
        for k in daily.columns:
            up, dn = L[L[k] > 0.5], L[L[k] <= 0.5]
            t_rise_better = DF.welch(up.r, dn.r)
            print(f"  {k:<6} BTC.D rising: {len(up):4d} longs avg {up.r.mean():+.3f}R (total {up.r.sum():+.0f}R) | falling: {len(dn):4d} avg {dn.r.mean():+.3f}R"
                  f" (total {dn.r.sum():+.0f}R)  rising-minus-falling t {t_rise_better:+.2f}")
            res.setdefault(k, {})[name] = dict(t=t_rise_better, up_sum=up.r.sum(), dn_sum=dn.r.sum())
    print("\nVERDICTS")
    for k, d in res.items():
        p = [d[n] for n in d]
        habit = all(x["t"] < -1.5 and x["up_sum"] <= 0 for x in p)
        old = [d[n] for n in d if n.startswith("2019")][0]
        opposite = old["t"] > 1.5 and old["dn_sum"] <= 0
        print(f"  {k:<6} HABIT (skip longs when BTC.D rising): {'PASS' if habit else 'REJECT'}   "
              f"OPPOSITE (only long when BTC.D rising): {'PASS' if opposite else 'REJECT'}")


if __name__ == "__main__":
    main()
