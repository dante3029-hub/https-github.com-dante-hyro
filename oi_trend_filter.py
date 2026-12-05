#!/usr/bin/env python3
"""oi_trend_filter.py -- does 'OI rising' improve the proven trend rules? Majors only. Fixed before running (6 Dec 2026).
  rules    trend 10/40 (sign of SMA10 - SMA40) and Turtle System 2 (turtle.positions 55/20, 2N stop), daily
  filter   hold the rule's position only while the coin's 7-day OI change (to the close of t-1) is > 0; otherwise flat
  book     hist_test.vol_book: equal volatility, gross 1, 0.085%/side, signal at t-1 held over t
  universe majors with OI: BTC ETH BNB XRP SOL ADA DOGE TRX LINK AVAX DOT LTC BCH ATOM ETC XLM (missing ones skipped)
  verdict  PASS only if the filtered Sharpe beats the unfiltered Sharpe for BOTH rules in BOTH windows
           (2023-26 here; Dec 2021 - Jan 2023 with --hist on the server)"""
import sys, math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import hist_test as HT, turtle as TU
MAJORS = "BTC ETH BNB XRP SOL ADA DOGE TRX LINK AVAX DOT LTC BCH ATOM ETC XLM".split()
def run(dates, H, L, C, OI, window, label):
    T, N = C.shape; R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1; FN = np.zeros((T, N))
    s10, s40 = pd.DataFrame(C).rolling(10).mean().to_numpy(), pd.DataFrame(C).rolling(40).mean().to_numpy()
    rules = {"trend 10/40": np.where(np.isfinite(s40), np.sign(s10 - s40), np.nan),
             "Turtle S2": np.column_stack([TU.positions(H[:, j], L[:, j], C[:, j], 55, 20) for j in range(N)])}
    oi7 = OI / np.roll(OI, 7, axis=0) - 1; oi7[:7] = np.nan; up = np.r_[np.full((1, N), np.nan), oi7[:-1]] > 0   # known at t-1
    shp = lambda x: x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0.0; wins = []
    print(f"\n  OI-rising filter on trend rules -- {label}: {N} majors, {dates[window][0].date()} -> {dates[window][-1].date()}\n")
    for name, sig in rules.items():
        f = np.where(np.isfinite(sig), np.where(up, sig, 0.0), np.nan)
        a, b = HT.vol_book(sig, C, R, FN)[window], HT.vol_book(f, C, R, FN)[window]
        ea, eb = np.cumprod(1 + a), np.cumprod(1 + b); better = shp(b) > shp(a); wins.append(better)
        print(f"  {name:<12} unfiltered Sharpe {shp(a):5.2f}  DD {(ea/np.maximum.accumulate(ea)-1).min()*100:5.0f}%   |   OI-rising only Sharpe {shp(b):5.2f}"
              f"  DD {(eb/np.maximum.accumulate(eb)-1).min()*100:5.0f}%  time in market {np.nanmean(np.abs(f[window]) > 0)*100:.0f}% vs {np.nanmean(np.abs(sig[window]) > 0)*100:.0f}%"
              f"   {'filter helps' if better else 'filter hurts'}")
    print(f"  this window: {'filter helped both rules' if all(wins) else 'filter did NOT help both rules'}")
def main():
    if "--hist" in sys.argv:
        import hist_oi as HO
        px, fn = HT.download(); P = HT.panels(px, fn); coins = [c for c in MAJORS if c in P["coins"]]
        oi = HO.download_oi(coins); dates = P["dates"]; idx = [P["coins"].index(c) for c in coins]
        OI = pd.DataFrame({c: oi.get(c, pd.Series(dtype=float)) for c in coins}).reindex(dates).to_numpy(float)
        keep = np.isfinite(OI).sum(axis=0) > 60; idx = [i for i, k in zip(idx, keep) if k]; OI = OI[:, keep]
        window = (dates >= pd.Timestamp(HO.D0) + pd.Timedelta(days=10)) & (dates <= pd.Timestamp(HO.D1))
        run(dates, P["H"][:, idx], P["L"][:, idx], P["PX"][:, idx], OI, window, "Binance Dec 2021 - Jan 2023")
    else:
        import event_audit as EA
        cols, ois = {}, {}
        for c in MAJORS:
            try: o = pd.read_csv(f"oi_data/{c}_oi_1h.csv"); o.index = pd.to_datetime(o.timestamp, unit="ms")
            except FileNotFoundError: continue
            cols[c] = EA.load_bars(c, 1).resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
            ois[c] = o.open_interest.resample("1D").last()
        dates = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in cols.values()])))
        M = lambda f: pd.DataFrame({k: v[f] for k, v in cols.items()}).reindex(dates).to_numpy(float, copy=True)
        OI = pd.DataFrame(ois).reindex(dates).to_numpy(float)
        window = dates >= dates[HT.WARMUP + 60]
        run(dates, M("high"), M("low"), M("close"), OI, window, "2023-26")
if __name__ == "__main__":
    main()
