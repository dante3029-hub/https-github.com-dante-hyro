#!/usr/bin/env python3
"""
dom_filter_hist.py -- Dante's habit as a filter on his verified 4h Supertrend system (9 Dec 2026):
"if BTC dominance looks strong, skip alt LONGS (keep shorts), especially if BTC looks weak". SERVER script (needs
BTC); needs dante_st_hist.py and dom_bias_hist.py in the same folder; reuses their cached 4h candles.

DOMINANCE MEASURES (all ex-stablecoins: BTC vs an alt basket; all known at the signal candle's close):
  M1 EMA        daily alt/BTC ratio (equal-weight alts) below its 20-day EMA                -> dominance rising
  M2 SIZE       same, alts weighted by 30-day dollar volume (stand-in for market cap)       -> dominance rising
  M3 SLOPE      10-day change of the equal-weight alt/BTC ratio below -0.5 x a normal 10-day move
  M4 DAILY+4H   M1 is rising AND the 4h alt/BTC ratio is below its 20-bar EMA
FILTERS (shorts are never touched):
  F1 skip a LONG when dominance is rising
  F2 skip a LONG when dominance is rising AND BTC is below its 20-day EMA
Trades: every verified-system trade (unchanged rules) is generated once, then tagged with the measures at its
signal candle; a filter removes the tagged longs. (Removing a trade can free the coin for a later signal; that
small effect is ignored here.)
PRE-REGISTERED BAR for each of the 8 filters, in BOTH periods:
  (a) the skipped longs did worse than the kept longs: Welch t of (kept - skipped) > 1.5, and
  (b) the skipped longs lost money in total (sum of R <= 0), so skipping them can't lower total profit.
Periods: 2019-09 -> 2023-01 (~58 coins incl. dead) and 2023-01 -> 2026-11 (25 liquid coins + BTC).
USAGE  python3 dom_filter_hist.py
"""
import math
from datetime import date
import numpy as np, pandas as pd
import dante_st_hist as H, dom_bias_hist as DB


def measures(bars):
    """per-day / per-4h series, each indexed by the time it becomes known."""
    C4 = pd.DataFrame({k: v.close for k, v in bars.items()}).sort_index()
    DV4 = pd.DataFrame({k: v.close * v.volume for k, v in bars.items()}).sort_index()
    Cd = C4.resample("1D").last(); DVd = DV4.resample("1D").sum()
    lr = np.log(Cd).diff(); alts = [c for c in Cd.columns if c != "BTC"]
    eq = lr[alts].mean(axis=1, skipna=True)
    w = DVd[alts].rolling(30, min_periods=10).mean().shift(1).where(lr[alts].notna())
    w = w.div(w.sum(axis=1), axis=0)
    vw = (w * lr[alts].fillna(0)).sum(axis=1)
    ratio_eq = (eq - lr["BTC"]).fillna(0).cumsum()               # log alt/BTC ratio
    ratio_vw = (vw - lr["BTC"]).fillna(0).cumsum()
    m1 = ratio_eq < ratio_eq.ewm(span=20, adjust=False).mean()
    m2 = ratio_vw < ratio_vw.ewm(span=20, adjust=False).mean()
    d = (eq - lr["BTC"])
    chg = d.rolling(10).sum(); band = 0.5 * d.rolling(60, min_periods=40).std() * math.sqrt(10)
    m3 = (chg < -band).where(band.notna(), False)
    btc_weak = Cd["BTC"] < Cd["BTC"].ewm(span=20, adjust=False).mean()
    known = Cd.index + pd.Timedelta("1D")                         # a day's value is usable after its close
    daily = pd.DataFrame({"M1": m1.values, "M2": m2.values, "M3": m3.values, "BTCW": btc_weak.values}, index=known).astype(float)
    daily.iloc[:40] = np.nan
    lr4 = np.log(C4).diff()
    r4 = (lr4[alts].mean(axis=1, skipna=True) - lr4["BTC"]).fillna(0).cumsum()
    h4 = pd.Series((r4 < r4.ewm(span=20, adjust=False).mean()).values, index=C4.index + pd.Timedelta("4h"))
    return daily, h4


def asof(series_or_frame, times):
    """last value known at or before each time (NaN before the first)."""
    pos = np.searchsorted(series_or_frame.index.values, times.values, side="right") - 1
    vals = series_or_frame.to_numpy(dtype=float)
    out = np.where((pos >= 0)[:, None] if vals.ndim == 2 else pos >= 0, vals[np.clip(pos, 0, None)], np.nan)
    return out


def tag(trades, daily, h4):
    t_known = trades.ts + pd.Timedelta("4h")                      # signal candle close
    dd = asof(daily.sort_index(), t_known)
    hh = asof(h4.sort_index().astype(float), t_known)
    out = trades.copy()
    for j, k in enumerate(daily.columns):
        out[k] = dd[:, j]
    m1 = out["M1"].to_numpy()
    out["M4"] = np.where(np.isfinite(m1) & np.isfinite(hh), ((m1 > 0.5) & (hh > 0.5)).astype(float), np.nan)
    return out.dropna(subset=["M1", "M2", "M3", "M4", "BTCW"])


def welch(a, b):
    if len(a) < 5 or len(b) < 5:
        return np.nan
    return (a.mean() - b.mean()) / math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def main():
    rg = np.random.default_rng(66)
    results = {}
    for name, start, end, syms in (("2019-23 (never seen)", date(2019, 9, 1), date(2023, 1, 31), H.SYMBOLS),
                                   ("2023-26", date(2023, 1, 1), date(2026, 11, 30), DB.RECENT)):
        H.START, H.END, H.SYMBOLS, H.TF = start, end, syms, "4h"
        print(f"\nloading 4h candles for {name} ...", flush=True)
        bars = H.load()
        daily, h4 = measures(bars)
        T = tag(DB.run(bars, None, rg), daily, h4)
        L = T[T.side > 0]; S = T[T.side < 0]
        print(f"\n== {name}: {len(T)} trades ({len(L)} long avg {L.r.mean():+.3f}R, {len(S)} short avg {S.r.mean():+.3f}R), total {T.r.sum():+.0f}R ==")
        for m in ("M1", "M2", "M3", "M4"):
            for f in ("F1", "F2"):
                skip = (L[m] > 0.5) if f == "F1" else ((L[m] > 0.5) & (L.BTCW > 0.5))
                sk, kp = L[skip], L[~skip]
                t = welch(kp.r, sk.r)
                ok = (t > 1.5) and (sk.r.sum() <= 0)
                results.setdefault((m, f), []).append(ok)
                print(f"  {m} {f}: skip {len(sk):4d} longs (avg {sk.r.mean():+.3f}R, total {sk.r.sum():+.0f}R) | keep {len(kp):4d} (avg {kp.r.mean():+.3f}R)"
                      f"  kept-vs-skipped t {t:+.2f}  -> system total {T.r.sum() - sk.r.sum():+.0f}R  {'meets' if ok else 'fails'}")
    print("\nVERDICTS (must meet the bar in both periods):")
    names = {"M1": "EMA (equal weight)", "M2": "EMA (size weighted)", "M3": "10-day slope", "M4": "daily + 4h agree",
             "F1": "skip longs if dominance rising", "F2": "... and BTC below its 20-day EMA"}
    for (m, f), oks in results.items():
        print(f"  {m} {names[m]:<20} {f} {names[f]:<34} {'PASS' if all(oks) else 'REJECT'}")


if __name__ == "__main__":
    main()
