"""dante_filter_hunt.py -- PRE-REGISTERED (17 Dec 2026, committed before running): a deeper search for a filter that
beats the daily Supertrend(10,3) on the PROVEN Dante system (4h and 8h, new exit, volume > 1.5x kept). 25 coins,
2023-26, same fees and random control as dante_st_system.py. Every filter is known at the candle's close (daily
values only from the last COMPLETED day).

FILTERS (long allowed when the filter says +1, short when -1, 0 blocks both)
  FD  daily Supertrend(10,3) of the coin (current rule)
  G0  FD re-built here (parity check: must give the same trades as FD)
  G1  daily Supertrend(10,2)    -- faster: flips on a smaller move (Dante: "coins must surge 20% to flip")
  G2  daily Supertrend(10,1.5)  -- faster still
  G3  coin's daily close vs its daily EMA 50
  G4  MARKET: daily Supertrend(10,3) of an equal-weight index of all 25 coins
  G5  BREADTH: share of coins closing above their daily EMA 50 (> 55% longs, < 45% shorts, between: none)
  G6  RELATIVE STRENGTH: coin's 21-day return in the top half of the 25 coins (longs) / bottom half (shorts)
  G7  FD and G4 agree (coin AND market trend)
  G8  FD and G6 agree (coin trend AND relative strength)
BAR (8 new filters x 2 timeframes): a filter goes to the never-seen 2019-23 check only if, on 4h AND 8h, its avg R
  beats FD in BOTH halves and its excess t > 2.3 on 4h. Nothing is adopted without that 2019-23 pass.
"""
import numpy as np
import pandas as pd
import dante_st_system as D
import dante_exit_test as X
import hist_test as HT

D.simulate = X.VARIANTS["B no TP1, ST flip only"]
_prep = D.prep


def align(daily_vals: pd.Series, idx: pd.DatetimeIndex, tf: str) -> np.ndarray:
    """value of each completed day (known at the next 00:00) at each candle's close"""
    s = pd.Series(daily_vals.to_numpy(), index=daily_vals.index + pd.Timedelta("1D")).sort_index()
    close_t = idx + pd.Timedelta(tf)
    return s.reindex(s.index.union(close_t)).ffill().reindex(close_t).to_numpy()


def daily_frames(raw):
    dd = {k: v.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna() for k, v in raw.items()}
    C = pd.DataFrame({k: v.close for k, v in dd.items()})
    return dd, C


def market_series(raw):
    dd, C = daily_frames(raw)
    ret = C.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    idxc = (1 + ret).cumprod().to_numpy()
    mkt = pd.Series(HT.supertrend_dir(idxc, idxc, idxc, 10, 3.0), index=C.index)
    above = pd.DataFrame({k: (v.close > v.close.ewm(span=50, adjust=False).mean()).astype(float).where(v.close.notna())
                          for k, v in dd.items()})
    share = above.mean(axis=1)
    breadth = pd.Series(np.where(share > 0.55, 1.0, np.where(share < 0.45, -1.0, 0.0)), index=share.index)
    mom = C / C.shift(21) - 1
    rk = mom.rank(axis=1, pct=True)
    rs = pd.DataFrame(np.where(rk > 0.5, 1.0, np.where(rk <= 0.5, -1.0, np.nan)), index=C.index, columns=C.columns).where(mom.notna())
    return dd, mkt, breadth, rs


def make(kind, ctx, coin_of):
    dd, mkt, breadth, rs = ctx

    def prep(d, d1h, tf):
        P = _prep(d, d1h, tf)
        if kind == "FD":
            return P
        coin = coin_of[id(d1h)]; day = dd[coin]
        h, l, c = (day[k].to_numpy(float) for k in ("high", "low", "close"))
        own = lambda m: align(pd.Series(HT.supertrend_dir(h, l, c, 10, m), index=day.index), d.index, tf)
        if kind == "G0":
            f = own(3.0)
        elif kind == "G1":
            f = own(2.0)
        elif kind == "G2":
            f = own(1.5)
        elif kind == "G3":
            f = align(pd.Series(np.sign(c - pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()), index=day.index), d.index, tf)
        elif kind == "G4":
            f = align(mkt, d.index, tf)
        elif kind == "G5":
            f = align(breadth, d.index, tf)
        elif kind == "G6":
            f = align(rs[coin], d.index, tf)
        elif kind == "G7":
            a, b = P["daily"], align(mkt, d.index, tf); f = np.where(a == b, a, 0.0)
        else:
            a, b = P["daily"], align(rs[coin], d.index, tf); f = np.where(a == b, a, 0.0)
        P["daily"] = f
        return P
    return prep


NAMES = {"FD": "daily ST 10/3 (current)", "G0": "parity: FD rebuilt", "G1": "daily ST 10/2", "G2": "daily ST 10/1.5",
         "G3": "daily EMA 50", "G4": "market index ST", "G5": "breadth EMA 50", "G6": "relative strength",
         "G7": "coin ST + market ST", "G8": "coin ST + rel. strength"}
if __name__ == "__main__":
    summary = {}
    for tf in ("4h", "8h"):
        bars, raw = D.load(tf)
        coin_of = {id(v): k for k, v in raw.items()}
        ctx = market_series(raw)
        print(f"\n== {tf} ==", flush=True)
        for k, nm in NAMES.items():
            D.prep = make(k, ctx, coin_of)
            df = D.run(bars, raw, tf, np.random.default_rng(2026))
            D.report(f"{k} {nm}", df, tmin=2.3)
            mid = df.ts.sort_values().iloc[len(df) // 2]
            summary[(tf, k)] = (df.r.mean(), df[df.ts < mid].r.mean(), df[df.ts >= mid].r.mean(), len(df), df.r.sum())
    print("\n  PRE-REGISTERED: goes to 2019-23 only if it beats FD in both halves on 4h AND 8h (and t > 2.3 on 4h above)")
    for k in list(NAMES)[2:]:
        cells = []; ok = True
        for tf in ("4h", "8h"):
            a, h1, h2, n, tot = summary[(tf, k)]; b = summary[(tf, "FD")]
            ok &= h1 > b[1] and h2 > b[2]
            cells.append(f"{tf} {a:+.3f}R ({h1:+.3f}/{h2:+.3f}) {tot:+.0f}R {n}tr")
        print(f"    {k} {NAMES[k]:<24} " + " | ".join(cells) + f"  -> {'beats daily in all 4 halves' if ok else 'no'}")
    for tf in ("4h", "8h"):
        a, h1, h2, n, tot = summary[(tf, "FD")]
        print(f"    (FD {tf}: {a:+.3f}R ({h1:+.3f}/{h2:+.3f}) {tot:+.0f}R {n} trades)")
