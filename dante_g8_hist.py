#!/usr/bin/env python3
"""dante_g8_hist.py -- PRE-REGISTERED (17 Dec 2026, committed before the 2019-23 run): the G8 filter from
dante_filter_hunt.py on Binance USDT-M 2019-23 (NEVER SEEN, dead coins included), Dante's system with the new exit.
G8 = the coin's daily Supertrend(10,3) agrees (current rule) AND relative strength agrees: longs only when the coin's
21-day return is in the top half of all coins trading that day, shorts only in the bottom half.
On 2023-26 G8 beat the daily filter in all four halves: 4h +0.215R (+0.206 / +0.224) vs +0.169R, t 2.49;
8h +0.374R (+0.351 / +0.396) vs +0.235R. It takes ~40% fewer trades.
VERDICT  G8 replaces the daily filter only if on 2019-23: 4h excess t > 2.0, avg R > 0, both halves > 0, AND its avg R
         beats the daily filter's in both halves on 4h AND on 8h.
USAGE  python3 dante_g8_hist.py      (server; needs dante_st_hist.py and dante_exit_hist.py; klines cached in ~/binance_hist)
"""
import sys
import numpy as np
import pandas as pd
import dante_st_hist as D
import dante_exit_hist as X

D.simulate = X.VARIANTS["B no TP1, ST flip only"]
_prep = D.prep
CUR = {}


def rel_strength(bars):
    C = pd.DataFrame({k: v.close.resample("1D").last() for k, v in bars.items()})
    mom = C / C.shift(21) - 1
    rk = mom.rank(axis=1, pct=True)
    return pd.DataFrame(np.where(rk > 0.5, 1.0, -1.0), index=C.index, columns=C.columns).where(mom.notna())


def align(s, idx, tf):
    s = pd.Series(s.to_numpy(), index=s.index + pd.Timedelta("1D")).sort_index()
    t = idx + pd.Timedelta(tf)
    return s.reindex(s.index.union(t)).ffill().reindex(t).to_numpy()


def prep_g8(d, d1h, tf):
    P = _prep(d, d1h, tf)
    rs = align(CUR["rs"][CUR["coin_of"][id(d)]], d.index, tf)
    P["daily"] = np.where(P["daily"] == rs, P["daily"], 0.0)
    return P


def halves(df):
    return df[df.ts < D.SPLIT].r.mean(), df[df.ts >= D.SPLIT].r.mean()


def main():
    res = {}
    for tf in ("4h", "8h"):
        D.TF = tf
        print(f"\nLoading Binance {tf} 2019-23 ...", flush=True)
        bars = D.load()
        CUR["rs"] = rel_strength(bars); CUR["coin_of"] = {id(v): k for k, v in bars.items()}
        print(f"\n== {tf}, new exit, {len(bars)} coins, 2019-23 ==", flush=True)
        for lab, pf in (("daily filter (current)", _prep), ("G8 daily + rel. strength", prep_g8)):
            D.prep = pf
            df = D.report(f"{tf} {lab}", D.run(bars, bars, tf, np.random.default_rng(2019)), tmin=2.0)
            res[(tf, lab[:2])] = df
    print("\n  PRE-REGISTERED VERDICT")
    ok = True
    for tf in ("4h", "8h"):
        a, b = res[(tf, "G8")], res[(tf, "da")]
        ga, gb = halves(a), halves(b)
        beat = ga[0] > gb[0] and ga[1] > gb[1]
        ok &= beat
        print(f"    {tf}: G8 {a.r.mean():+.3f}R (halves {ga[0]:+.3f} / {ga[1]:+.3f}, {len(a)} trades) vs daily {b.r.mean():+.3f}R "
              f"({gb[0]:+.3f} / {gb[1]:+.3f}, {len(b)} trades) -> {'beats daily in both halves' if beat else 'does not'}")
    print("    (also needs the 4h G8 line above to show PASS at t > 2.0)")
    print(f"    G8 {'REPLACES the daily filter' if ok else 'does NOT replace the daily filter'} (if the 4h line passed)")


if __name__ == "__main__":
    main()
