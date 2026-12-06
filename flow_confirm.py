#!/usr/bin/env python3
"""
flow_confirm.py -- order-flow confirmation on the 12h Supertrend + structure flip (6 Dec 2026).

System (unchanged): 12h Supertrend(10,3) + structure (swing 10), enter at the flip, engulfing /
swing exit (ms_exits E2). A trade is TAKEN only if its entry bar passes the filter; exits untouched.
Filters, fixed before the run (all measured on the 12h entry bar, from 1h data, known at its close):
  OI       open interest rose over the bar AND price moved in the trade's direction over the bar
           (new positions with the move, not short covering / long liquidation)
  CVD      taker buy minus taker sell volume over the bar agrees with the trade's side
  VOL      bar volume > 1.5x its 20-bar average
  FUND     skip if funding is already stretched in the trade's direction: 3-day mean funding above
           its own 90-day 80th percentile (longs) / below its 20th percentile (shorts); coins with
           no funding data pass
  OI+CVD   both
  ALL      all four
Universe: coins with OI and taker data (25), 2023-26. Cells: 6 -> bar t > 2.5 AND better than the
unfiltered system on the same coins in both halves. Book, control and null as ms_lab.
USAGE  python3 -u flow_confirm.py
"""
import math, os
import numpy as np, pandas as pd
import ms_lab as M, ms_exits as X, v29_test as V, setup_lab as S

D0 = pd.Timestamp("2023-01-01")
_C = {}


def load12():
    out = {}
    for f in sorted(os.listdir("oi_data")):
        coin = f.split("_oi_")[0]
        tp = f"{V.PERP}/{coin}_1h.csv"
        if not os.path.exists(tp):
            continue
        try:
            k = pd.read_csv(tp)
            oi = pd.read_csv(f"oi_data/{f}")
        except Exception as e:
            print(f"  skip {coin}: {e}"); continue
        k.index = pd.to_datetime(k.open_time, unit="ms"); k = k.sort_index()
        k = k[["open", "high", "low", "close", "volume", "taker_buy"]].apply(pd.to_numeric, errors="coerce").dropna()
        oi.index = pd.to_datetime(oi.timestamp, unit="ms"); oi = oi.sort_index()
        k["oi"] = pd.to_numeric(oi.open_interest, errors="coerce").reindex(k.index, method="ffill", tolerance=pd.Timedelta("2h"))
        fp = f"funding_data/{coin}_funding.csv"
        if os.path.exists(fp):
            fd = pd.read_csv(fp); fd.index = pd.to_datetime(fd.ts, unit="ms")
            k["fund"] = fd.rate.sort_index().resample("1h").sum().reindex(k.index).fillna(0.0)
        else:
            k["fund"] = np.nan
        k = k[k.index >= D0]
        b = k.resample("12h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
                                   "taker_buy": "sum", "oi": "last", "fund": "sum"}).dropna(subset=["close"])
        if len(b) > 600:
            out[coin] = b
    return out


def filters(d):
    c = d.close.to_numpy(float); oi = d.oi.to_numpy(float); vol = d.volume.to_numpy(float)
    delta = (2 * d.taker_buy - d.volume).to_numpy(float)
    dc = np.r_[np.nan, np.diff(c)]; doi = np.r_[np.nan, np.diff(oi)]
    vavg = pd.Series(vol).rolling(20).mean().shift(1).to_numpy()
    f3 = d.fund.rolling(6).mean()
    hi = f3.rolling(180, min_periods=60).quantile(0.8).to_numpy(); lo = f3.rolling(180, min_periods=60).quantile(0.2).to_numpy()
    f3 = f3.to_numpy()
    return dict(dc=dc, doi=doi, delta=delta, vol=vol, vavg=vavg, f3=f3, fhi=hi, flo=lo)


def ok_at(F, t, side, kind):
    oi_ok = np.isfinite(F["doi"][t]) and F["doi"][t] > 0 and np.sign(F["dc"][t]) == side
    cvd_ok = np.sign(F["delta"][t]) == side
    vol_ok = np.isfinite(F["vavg"][t]) and F["vol"][t] > 1.5 * F["vavg"][t]
    if not np.isfinite(F["f3"][t]) or not np.isfinite(F["fhi"][t]):
        fund_ok = True
    else:
        fund_ok = not ((side > 0 and F["f3"][t] > F["fhi"][t]) or (side < 0 and F["f3"][t] < F["flo"][t]))
    return {"OI": oi_ok, "CVD": cvd_ok, "VOL": vol_ok, "FUND": fund_ok,
            "OI+CVD": oi_ok and cvd_ok, "ALL": oi_ok and cvd_ok and vol_ok and fund_ok}[kind]


def build(kind, o, h, l, c):
    p = X.build("E2", o, h, l, c, 10)
    if kind == "none":
        return p
    F = _C["F"]; out = p.copy(); keep = False
    for t in range(len(p)):
        v = p[t]
        if not np.isfinite(v):
            continue
        prev = p[t - 1] if t > 0 and np.isfinite(p[t - 1]) else 0.0
        if v != 0 and v != prev:
            keep = bool(ok_at(F, t, v, kind))
        if v != 0 and not keep:
            out[t] = 0.0
    return out


def ev(bars, kind, rg):
    M.build = lambda k, h, l, c, n: build(kind, _C["o"], h, l, c)
    ss, cc, tr = [], [], 0
    for coin, d in bars.items():
        _C["o"] = d.open.to_numpy(float); _C["F"] = filters(d)
        s, c, t = M.evaluate({coin: d}, "x", 10, rg)
        ss.append(s.rename(coin)); cc.append(c.rename(coin)); tr += t
    return pd.concat(ss, axis=1).mean(axis=1), pd.concat(cc, axis=1).mean(axis=1), tr


def main():
    rg = np.random.default_rng(15)
    sr = lambda y: y.mean() / y.std() * math.sqrt(365)
    bars = load12()
    nf = sum(d.fund.notna().any() and d.fund.abs().sum() > 0 for d in bars.values())
    print(f"{len(bars)} coins with OI + taker data (funding for {nf}), 12h, 2023-26\n")
    s0, c0, t0 = ev(bars, "none", rg)
    M.report("unfiltered flip", s0, c0, t0, tmin=99)
    mid = s0.index[len(s0) // 2]
    for k in ("OI", "CVD", "VOL", "FUND", "OI+CVD", "ALL"):
        s1, c1, t1 = ev(bars, k, rg)
        M.report(f"+ {k}", s1, c1, t1, tmin=2.5)
        b1 = sr(s1[s1.index < mid]) - sr(s0[s0.index < mid]); b2 = sr(s1[s1.index >= mid]) - sr(s0[s0.index >= mid])
        print(f"      vs unfiltered: Sharpe {sr(s1) - sr(s0):+.2f} (halves {b1:+.2f} / {b2:+.2f})"
              f"  -> {'better in both halves' if b1 > 0 and b2 > 0 else 'not better in both halves'}")
    # null: real flow columns, fake prices -- a flow filter should not create an edge on random prices
    print("\n== null: random-walk prices with the real OI / volume / funding ==")
    for seed in (1, 2):
        fake = S.fake_world(bars, seed)
        for coin in fake:
            for col in ("volume", "taker_buy", "oi", "fund"):
                fake[coin][col] = bars[coin][col].to_numpy()
        for k in ("none", "OI+CVD", "ALL"):
            M.report(f"fake{seed} {k}", *ev(fake, k, rg), tmin=99)


if __name__ == "__main__":
    main()
