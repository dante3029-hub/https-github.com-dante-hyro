#!/usr/bin/env python3
"""
dom_bias_hist.py -- BTC-dominance MACD as a long/short switch for Dante's verified 4h Supertrend system.
Runs on the SERVER (needs BTC; Binance public archive). Needs dante_st_hist.py in the same folder.

DOMINANCE PROXY (TradingView's BTC.D has no free history): alt index = cumulative (equal-weight daily log return
of every non-BTC coin in the universe that day  minus  BTC's daily log return). Alt index up = alts gaining on BTC
= dominance falling.
SWITCH, fixed before the run: MACD(12,26,9) on the daily alt index, from the last COMPLETED day:
   MACD above its signal (dominance falling)  -> only LONG signals are taken
   MACD below its signal (dominance rising)   -> only SHORT signals are taken
Everything else is the verified system unchanged (dante_st_hist.py rules, 0.085% per side).
PERIODS: 2019-09 -> 2023-01 (the ~58 coins incl. dead ones) and 2023-01 -> 2026-11 (25 liquid coins + BTC).
PRE-REGISTERED BAR: the switched system beats the unswitched one on average R in BOTH periods, AND its own excess
over random entries has t > 2.0 in both periods with both halves positive. Otherwise reject.
USAGE  python3 dom_bias_hist.py            (first run downloads the 2023-26 4h candles: ~10-20 min)
"""
import math, sys
from datetime import date
import numpy as np, pandas as pd
import dante_st_hist as H

RECENT = """BTC ETH BNB XRP ADA DOGE SOL DOT AVAX LINK LTC BCH TRX XLM NEAR FIL UNI AAVE SUI WLD LDO ZEC HYPE
1000PEPE 1000SHIB""".split()


def alt_index_bias(bars):
    """daily MACD switch: +1 = dominance falling (longs), -1 = dominance rising (shorts), indexed by the time
    it becomes known (the close of that day)."""
    closes = pd.DataFrame({k: v.close.resample("1D").last() for k, v in bars.items()})
    lr = np.log(closes).diff()
    if "BTC" not in lr:
        raise RuntimeError("BTC missing from the universe: cannot build the dominance proxy")
    alts = lr.drop(columns=["BTC"]).mean(axis=1, skipna=True)
    idx = (alts - lr["BTC"]).fillna(0.0).cumsum()
    macd = idx.ewm(span=12, adjust=False).mean() - idx.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    bias = pd.Series(np.where(macd > sig, 1.0, -1.0), index=idx.index)
    bias.iloc[:35] = np.nan                                   # MACD warm-up
    return pd.Series(bias.values, index=bias.index + pd.Timedelta("1D")), idx


def run(bars, bias, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        P = H.prep(d, d, "4h"); n = len(d); busy = -1; tr = P["tr"]
        close_t = d.index + pd.Timedelta("4h")
        b = bias.reindex(bias.index.union(close_t)).ffill().reindex(close_t).to_numpy() if bias is not None else None
        for i in range(21, n - 2):
            if i <= busy or tr[i] == tr[i - 1] or tr[i] == 0 or tr[i - 1] == 0:
                continue
            side = int(tr[i])
            if not (np.isfinite(P["daily"][i]) and P["daily"][i] == side):
                continue
            if not (np.isfinite(P["vavg"][i]) and P["v"][i] > 1.5 * P["vavg"][i]):
                continue
            if b is not None and not (np.isfinite(b[i]) and b[i] == side):
                continue
            stop0 = H.stop_from_line(P, i, side)
            if not np.isfinite(stop0):
                continue
            res = H.simulate(P, i, side, stop0)
            if res is None:
                continue
            r, busy = res
            pct = abs(P["o"][i + 1] - stop0) / P["o"][i + 1]
            ctl = [x[0] for x in (H.simulate(P, s, side, P["o"][s + 1] * (1 - side * pct)) for s in rg.integers(30, n - 50, n_ctrl)) if x]
            rows.append((d.index[i], coin, side, r, float(np.mean(ctl)) if ctl else np.nan, busy - i, pct))
    return pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl", "bars", "pct"]).dropna().sort_values("ts")


def stats(df, split):
    df = df.assign(x=df.r - df.ctrl)
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    return dict(n=len(df), avg=df.r.mean(), ex=df.x.mean(), t=t, h1=df.x[df.ts < split].mean(), h2=df.x[df.ts >= split].mean(),
                longs=(df.side > 0).sum(), lavg=df.r[df.side > 0].mean(), savg=df.r[df.side < 0].mean())


def show(label, s):
    print(f"  {label:<28}{s['n']:5d} trades ({s['longs']} long)  avg {s['avg']:+.3f}R (longs {s['lavg']:+.3f}, shorts {s['savg']:+.3f})"
          f"  excess {s['ex']:+.3f}R  t {s['t']:+.2f}  halves {s['h1']:+.3f} / {s['h2']:+.3f}")


def main():
    rg = np.random.default_rng(55)
    verdict = []
    for name, start, end, syms, split in (("2019-23 (never seen)", date(2019, 9, 1), date(2023, 1, 31), H.SYMBOLS, pd.Timestamp("2021-07-01")),
                                          ("2023-26", date(2023, 1, 1), date(2026, 11, 30), RECENT, pd.Timestamp("2025-01-01"))):
        H.START, H.END, H.SYMBOLS, H.TF = start, end, syms, "4h"
        print(f"\n== {name}: loading 4h candles ==", flush=True)
        bars = H.load()
        bias, idx = alt_index_bias(bars)
        share = (bias.dropna() > 0).mean()
        print(f"  {len(bars)} coins; dominance falling (longs allowed) on {share*100:.0f}% of days")
        base, sw = stats(run(bars, None, rg), split), stats(run(bars, bias, rg), split)
        show("verified system (no switch)", base); show("+ dominance MACD switch", sw)
        ok = sw["avg"] > base["avg"] and sw["t"] > 2.0 and sw["h1"] > 0 and sw["h2"] > 0
        verdict.append(ok)
        print(f"  -> switch {'meets' if ok else 'FAILS'} the bar in this period")
    print(f"\nVERDICT: {'PASS' if all(verdict) else 'REJECT'} (must meet the bar in both periods)")


if __name__ == "__main__":
    main()
