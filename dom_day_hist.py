#!/usr/bin/env python3
"""
dom_day_hist.py -- the BTC dominance cheat sheet using simple "up or down for the day" (9 Dec 2026). SERVER script
(needs BTC); needs dante_st_hist.py in the same folder. Uses 1h Binance futures candles.

UP / DOWN = the sign of the move (no 'stable'):
  BTC        BTC's % change over the window
  BTC.D      dominance proxy change = BTC's change minus the alt basket's change over the same window
  alt basket every non-BTC coin listed that day, weighted by 1 / its 30-day daily volatility (known the day before)
CHEAT SHEET (fixed before the run):  D up -> SHORT alts (BTC up or down);  D down + BTC up -> LONG alts;
                                     D down + BTC down -> flat
VERSION 1 "today so far" (live intraday): at 12:00 UTC use the 00:00->12:00 moves; hold the basket 12:00 -> 24:00.
VERSION 2 "yesterday's candle": at 00:00 UTC use yesterday's full-day moves; hold the basket all day.
Costs 0.085% per side: V1 opens and closes every trading day (2 sides); V2 pays on each change of position.
Control: the same position series circularly shifted (50 draws) = same time long/short/flat, random days.
PRE-REGISTERED BAR (each version, both periods): Sharpe > 0, excess over the shifted control monthly t > 2.0,
both halves positive. Periods: 2019-09 -> 2023-01 (~58 coins incl. dead) and 2023-01 -> 2026-11 (25 liquid coins).
USAGE  python3 dom_day_hist.py     (first run downloads 1h candles for both periods: ~30-60 min)
"""
import math
from datetime import date
import numpy as np, pandas as pd
import dante_st_hist as H

FEE = 0.00085
RECENT = """BTC ETH BNB XRP ADA DOGE SOL DOT AVAX LINK LTC BCH TRX XLM NEAR FIL UNI AAVE SUI WLD LDO ZEC HYPE
1000PEPE 1000SHIB""".split()


def rule(d_up, b_up):
    return np.where(d_up, -1.0, np.where(b_up, 1.0, 0.0))


def legs(bars):
    O = pd.DataFrame({k: v.open for k, v in bars.items()}).sort_index()
    C = pd.DataFrame({k: v.close for k, v in bars.items()}).sort_index()
    days = pd.DatetimeIndex(sorted(set(C.index.normalize())))
    o00 = O.reindex(days)                                       # open of the 00:00 candle
    c11 = C.reindex(days + pd.Timedelta("11h"))                  # close of the 11:00 candle = price at 12:00
    c23 = C.reindex(days + pd.Timedelta("23h"))                  # close of the 23:00 candle = price at 24:00
    c11.index = days; c23.index = days
    am = c11 / o00 - 1                                           # 00 -> 12
    pm = c23 / c11 - 1                                           # 12 -> 24
    full = c23 / o00 - 1                                         # whole day
    dvol = np.log(c23).diff().rolling(30, min_periods=20).std().shift(1)
    alts = [c for c in C.columns if c != "BTC"]
    w = (1 / dvol[alts]).where(full[alts].notna()); w = w.div(w.sum(axis=1), axis=0)
    basket = lambda r: (w * r[alts].fillna(0)).sum(axis=1).where(w.notna().any(axis=1))
    return dict(btc_am=am["BTC"], btc_full=full["BTC"], alt_am=basket(am), alt_pm=basket(pm), alt_full=basket(full))


def sharpe(x):
    return x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0.0


def judge(label, pos, ret, cost, split, rg):
    ok = pos.notna() & ret.notna()
    pos, ret, cost = pos[ok], ret[ok], cost[ok]
    s = pos * ret - cost
    v = pos.to_numpy()
    draws = []
    for k in rg.integers(len(v) // 10, len(v) - len(v) // 10, 50):
        pp = pd.Series(np.roll(v, k), index=pos.index)
        cc = cost if label.startswith("V1") else pp.diff().abs().fillna(0) * FEE
        draws.append(pp * ret - (pp.abs() * 2 * FEE if label.startswith("V1") else cc))
    c = pd.concat(draws, axis=1).mean(axis=1)
    rand_sh = float(np.median([sharpe(dd) for dd in draws]))     # a typical single random run (not the average series)
    x = s - c; mo = x.groupby(x.index.to_period("M")).sum(); t = mo.mean() / (mo.std(ddof=1) / math.sqrt(len(mo)))
    h1, h2 = x[x.index < split].mean(), x[x.index >= split].mean()
    passed = sharpe(s) > 0 and t > 2.0 and h1 > 0 and h2 > 0
    print(f"  {label:<26} Sharpe {sharpe(s):+.2f} (halves {sharpe(s[s.index < split]):+.2f} / {sharpe(s[s.index >= split]):+.2f})"
          f"  random days (typical) {rand_sh:+.2f}  excess t {t:+.2f} ({int((mo>0).sum())}/{len(mo)})  halves {'+' if h1>0 else '-'}/{'+' if h2>0 else '-'}"
          f"  long {(pos>0).mean()*100:.0f}% short {(pos<0).mean()*100:.0f}%  -> {'meets' if passed else 'FAILS'}")
    return passed


def table(label, d_up, b_up, fwd):
    print(f"  {label}: alt basket return in the holding window, by state (avg %, days):")
    for du in (True, False):
        for bu in (True, False):
            m = (d_up == du) & (b_up == bu) & fwd.notna()
            f = fwd[m]
            if len(f) > 10:
                t = f.mean() / (f.std() / math.sqrt(len(f)))
                act = {(True, True): "short", (True, False): "short", (False, True): "LONG", (False, False): "flat"}[(du, bu)]
                print(f"     D {'up  ' if du else 'down'} BTC {'up  ' if bu else 'down'} -> {act:<5} {len(f):5d} days  {f.mean()*100:+.3f}%  (t {t:+.2f})")


def main():
    rg = np.random.default_rng(12)
    res = {"V1": [], "V2": []}
    for name, start, end, syms, split in (("2019-23 (never seen)", date(2019, 9, 1), date(2023, 1, 31), H.SYMBOLS, pd.Timestamp("2021-07-01")),
                                          ("2023-26", date(2023, 1, 1), date(2026, 11, 30), RECENT, pd.Timestamp("2025-01-01"))):
        H.START, H.END, H.SYMBOLS, H.TF = start, end, syms, "1h"
        print(f"\nloading 1h candles for {name} ...", flush=True)
        L = legs(H.load())
        print(f"\n== {name} ==")
        # V1: today so far (00->12) decides 12->24
        d_up1 = (L["btc_am"] - L["alt_am"]) > 0; b_up1 = L["btc_am"] > 0
        valid1 = L["btc_am"].notna() & L["alt_am"].notna()
        table("V1 today so far, holding 12:00->24:00", d_up1[valid1], b_up1[valid1], L["alt_pm"][valid1])
        pos1 = pd.Series(rule(d_up1, b_up1), index=L["btc_am"].index).where(valid1)
        res["V1"].append(judge("V1 today so far", pos1, L["alt_pm"], pos1.abs() * 2 * FEE, split, rg))
        # V2: yesterday's candle decides today
        d_up2 = ((L["btc_full"] - L["alt_full"]) > 0).shift(1); b_up2 = (L["btc_full"] > 0).shift(1)
        valid2 = L["btc_full"].shift(1).notna() & L["alt_full"].shift(1).notna()
        table("V2 yesterday's candle, holding the whole day", d_up2[valid2].astype(bool), b_up2[valid2].astype(bool), L["alt_full"][valid2])
        pos2 = pd.Series(rule(d_up2.fillna(False).astype(bool), b_up2.fillna(False).astype(bool)), index=L["btc_full"].index).where(valid2)
        res["V2"].append(judge("V2 yesterday's candle", pos2, L["alt_full"], pos2.diff().abs().fillna(0) * FEE, split, rg))
    for k in ("V1", "V2"):
        print(f"\nVERDICT {k}: {'PASS' if all(res[k]) else 'REJECT'} (must meet the bar in both periods)")


if __name__ == "__main__":
    main()
