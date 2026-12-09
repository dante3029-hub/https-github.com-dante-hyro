#!/usr/bin/env python3
"""
dom_cycle_hist.py -- the "Bitcoin dominance cycle" cheat sheet as a rule-based strategy (9 Dec 2026).
Runs on the SERVER (needs BTC). Needs dante_st_hist.py in the same folder (for the Binance downloader).

DEFINITIONS (fixed before the run; computed on the last COMPLETED daily candle, so usable live):
  BTC trend    10-day log return of BTC vs a band of 0.5 x (BTC's 60-day daily vol x sqrt(10)):
               above the band = UP, below = DOWN, inside = STABLE
  BTC.D trend  dominance proxy D = cumulative (BTC daily log return - equal-weight alt daily log return);
               its 10-day change vs 0.5 x (60-day vol of D's daily change x sqrt(10)), same three states
  Alt basket   equal weight of every non-BTC coin in the universe that day, each scaled by 1 / its 30-day vol
CHEAT SHEET -> POSITION on the alt basket (next day, held one day, re-checked daily):
  D up,   BTC up      -> SHORT     (sheet: alts decrease)
  D up,   BTC down    -> SHORT     (sheet: alts dump)
  D up,   BTC stable  -> flat      (sheet: accumulation)
  D down, BTC up      -> LONG      (sheet: alt season)
  D down, BTC down    -> flat      (sheet: alts stable)
  D down, BTC stable  -> LONG      (sheet: alts increase)
  D stable            -> flat      (the sheet has no row for it)
Costs: 0.085% per side on every change of position (whole basket).
Checks:
  1. Is the sheet right?  average alt-basket return over the NEXT 5 days in each state (vs all days)
  2. Does it pay?          Sharpe after costs; control = the same position series circularly shifted (same time
                           long/short/flat, wrong timing, 50 draws); also "always long alts" for reference
PRE-REGISTERED BAR (both periods): Sharpe > 0, excess over the shifted control with monthly t > 2.0, both halves > 0.
PART B -- "ETH.D up and ETH up -> alts pump" (added 9 Dec, before any result):
  ETH trend    ETH's 10-day log return, same band rule as BTC
  ETH.D trend  proxy E = cumulative (ETH daily log return - equal-weight daily log return of every OTHER coin incl. BTC)
  rule         ETH.D up AND ETH up -> LONG the alt basket WITHOUT BTC and ETH; otherwise flat
  same checks and the same pass bar, judged separately (VERDICT B)
PERIODS: 2019-09 -> 2023-01 (~58 coins incl. dead) and 2023-01 -> 2026-11 (25 liquid coins + BTC).
USAGE  python3 dom_cycle_hist.py
"""
import math
from datetime import date
import numpy as np, pandas as pd
import dante_st_hist as H

FEE = 0.00085
RECENT = """BTC ETH BNB XRP ADA DOGE SOL DOT AVAX LINK LTC BCH TRX XLM NEAR FIL UNI AAVE SUI WLD LDO ZEC HYPE
1000PEPE 1000SHIB""".split()
POS = {("up", "up"): -1, ("up", "down"): -1, ("up", "stable"): 0,
       ("down", "up"): 1, ("down", "down"): 0, ("down", "stable"): 1}
NAMES = {("up", "up"): "D up, BTC up -> short", ("up", "down"): "D up, BTC down -> short (dump)",
         ("up", "stable"): "D up, BTC stable -> flat", ("down", "up"): "D down, BTC up -> long (alt season)",
         ("down", "down"): "D down, BTC down -> flat", ("down", "stable"): "D down, BTC stable -> long"}


def state(series_lr, n=10, k=0.5):
    chg = series_lr.rolling(n).sum()
    band = k * series_lr.rolling(60, min_periods=40).std() * math.sqrt(n)
    return pd.Series(np.where(chg > band, "up", np.where(chg < -band, "down", "stable")), index=series_lr.index).where(band.notna())


def build(bars):
    C = pd.DataFrame({k: v.close for k, v in bars.items()}).sort_index()
    lr = np.log(C).diff()
    if "BTC" not in lr:
        raise RuntimeError("BTC missing")
    alt_lr = lr.drop(columns=["BTC"])
    dom_lr = lr["BTC"] - alt_lr.mean(axis=1, skipna=True)
    s_btc, s_dom = state(lr["BTC"]), state(dom_lr)
    vol = alt_lr.rolling(30, min_periods=20).std().shift(1)
    w = (1 / vol).where(alt_lr.notna())
    w = w.div(w.sum(axis=1), axis=0)
    raw = (w * alt_lr.fillna(0)).sum(axis=1)               # one day's basket return (inverse-vol weights)
    scale = 0.15 / math.sqrt(365) / raw.rolling(60, min_periods=40).std().shift(1)   # target ~15% vol
    basket = raw * scale
    build.scale = scale
    pos = pd.Series([POS.get((d, b), 0) if isinstance(d, str) and isinstance(b, str) else np.nan
                     for d, b in zip(s_dom, s_btc)], index=C.index)
    return pos, basket, s_dom, s_btc


def build_eth(bars):
    C = pd.DataFrame({k: v.close for k, v in bars.items()}).sort_index()
    lr = np.log(C).diff()
    if "ETH" not in lr or "BTC" not in lr:
        raise RuntimeError("ETH or BTC missing")
    others = lr.drop(columns=["ETH"]).mean(axis=1, skipna=True)
    s_ethd, s_eth = state(lr["ETH"] - others), state(lr["ETH"])
    alt_lr = lr.drop(columns=["BTC", "ETH"])
    vol = alt_lr.rolling(30, min_periods=20).std().shift(1)
    w = (1 / vol).where(alt_lr.notna()); w = w.div(w.sum(axis=1), axis=0)
    raw = (w * alt_lr.fillna(0)).sum(axis=1)
    scale = 0.15 / math.sqrt(365) / raw.rolling(60, min_periods=40).std().shift(1)
    pos = pd.Series(np.where((s_ethd == "up") & (s_eth == "up"), 1.0, 0.0), index=C.index).where(s_ethd.notna() & s_eth.notna())
    return pos, raw * scale, scale, s_ethd, s_eth


def evaluate_eth(name, bars, split, rg):
    pos, basket, scale, s_ethd, s_eth = build_eth(bars)
    ok = pos.notna() & basket.notna()
    pos, basket, scale = pos[ok], basket[ok], scale[ok]
    fwd = basket[::-1].rolling(5).sum()[::-1].shift(-1); base = fwd.mean()
    print(f"\n== PART B (ETH.D + ETH -> alts) {name} ==")
    print("  1. alt basket (ex BTC, ETH) over the NEXT 5 days, by ETH state:")
    for d in ("up", "down", "stable"):
        for e in ("up", "down", "stable"):
            m = (s_ethd.reindex(pos.index) == d) & (s_eth.reindex(pos.index) == e)
            f = fwd[m].dropna()
            if len(f) > 10:
                se = f.std() / math.sqrt(len(f) / 5)
                tag = "  <- the rule (long)" if (d, e) == ("up", "up") else ""
                print(f"     ETH.D {d:<6} ETH {e:<6} {m.sum():4d} days  next 5d {f.mean()*100:+.2f}  (all days {base*100:+.2f}, t {(f.mean()-base)/se:+.2f}){tag}")
    s = pnl(pos, basket, scale)
    v = pos.to_numpy()
    dr = [pnl(pd.Series(np.roll(v, k), index=pos.index), basket, scale) for k in rg.integers(len(v) // 10, len(v) - len(v) // 10, 50)]
    c = pd.concat(dr, axis=1).mean(axis=1).reindex(s.index); rand_sh = float(np.median([sharpe(dd) for dd in dr]))
    x = s - c; mo = x.groupby(x.index.to_period("M")).sum(); t = mo.mean() / (mo.std(ddof=1) / math.sqrt(len(mo)))
    h1, h2 = x[x.index < split].mean(), x[x.index >= split].mean()
    print(f"  2. Does it pay?  Sharpe {sharpe(s):+.2f} (halves {sharpe(s[s.index < split]):+.2f} / {sharpe(s[s.index >= split]):+.2f})"
          f"  | same time long at random dates (typical) {rand_sh:+.2f}  | always long alts {sharpe(basket):+.2f}")
    print(f"     time long {(pos > 0).mean()*100:.0f}%;  excess t {t:+.2f} ({int((mo>0).sum())}/{len(mo)} months)  halves {'+' if h1>0 else '-'}/{'+' if h2>0 else '-'}")
    passed = sharpe(s) > 0 and t > 2.0 and h1 > 0 and h2 > 0
    print(f"  -> {'meets' if passed else 'FAILS'} the bar in this period")
    return passed


def pnl(pos, basket, scale):
    """p decided at the close, held the next day; each unit of position change costs FEE on the scaled notional."""
    p = pos.shift(1)
    return (p * basket - p.diff().abs().fillna(0) * FEE * scale.reindex(p.index)).dropna()


def sharpe(x):
    return x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0.0


def evaluate(name, bars, split, rg):
    pos, basket, s_dom, s_btc = build(bars)
    ok = pos.notna() & basket.notna()
    pos, basket, scale = pos[ok], basket[ok], build.scale[ok]
    fwd = basket[::-1].rolling(5).sum()[::-1].shift(-1)    # next 5 days of the basket
    print(f"\n== {name}: {len(bars)} coins, {pos.index[0].date()} -> {pos.index[-1].date()} ==")
    print("  1. Is the sheet right? alt basket over the NEXT 5 days, by state (risk units, 0 = average day):")
    base = fwd.mean()
    for key, label in NAMES.items():
        m = (s_dom.reindex(pos.index) == key[0]) & (s_btc.reindex(pos.index) == key[1])
        f = fwd[m].dropna()
        if len(f) > 10:
            se = f.std() / math.sqrt(len(f) / 5)
            print(f"     {label:<38} {m.sum():4d} days  next 5d {f.mean()*100:+.2f}  (vs all days {base*100:+.2f}, t {(f.mean()-base)/se:+.2f})")
    s = pnl(pos, basket, scale)
    draws = []
    v = pos.to_numpy()
    for k in rg.integers(len(v) // 10, len(v) - len(v) // 10, 50):
        draws.append(pnl(pd.Series(np.roll(v, k), index=pos.index), basket, scale))
    c = pd.concat(draws, axis=1).mean(axis=1).reindex(s.index)
    rand_sh = float(np.median([sharpe(dd) for dd in draws]))
    x = s - c; mo = x.groupby(x.index.to_period("M")).sum(); t = mo.mean() / (mo.std(ddof=1) / math.sqrt(len(mo)))
    h1, h2 = x[x.index < split].mean(), x[x.index >= split].mean()
    longalts = basket.reindex(s.index)
    print(f"  2. Does it pay?  strategy Sharpe {sharpe(s):+.2f} (halves {sharpe(s[s.index < split]):+.2f} / {sharpe(s[s.index >= split]):+.2f})"
          f"  | same positions at random times (typical) {rand_sh:+.2f}  | always long alts {sharpe(longalts):+.2f}")
    print(f"     time long {(pos > 0).mean()*100:.0f}%, short {(pos < 0).mean()*100:.0f}%, flat {(pos == 0).mean()*100:.0f}%;"
          f"  excess t {t:+.2f} ({int((mo>0).sum())}/{len(mo)} months)  halves {'+' if h1>0 else '-'}/{'+' if h2>0 else '-'}")
    passed = sharpe(s) > 0 and t > 2.0 and h1 > 0 and h2 > 0
    print(f"  -> {'meets' if passed else 'FAILS'} the bar in this period")
    return passed


def main():
    rg = np.random.default_rng(77)
    res, res_b = [], []
    for name, start, end, syms, split in (("2019-23 (never seen)", date(2019, 9, 1), date(2023, 1, 31), H.SYMBOLS, pd.Timestamp("2021-07-01")),
                                          ("2023-26", date(2023, 1, 1), date(2026, 11, 30), RECENT, pd.Timestamp("2025-01-01"))):
        H.START, H.END, H.SYMBOLS, H.TF = start, end, syms, "1d"
        print(f"\nloading daily candles for {name} ...", flush=True)
        bars = H.load()
        res.append(evaluate(name, bars, split, rg))
        res_b.append(evaluate_eth(name, bars, split, rg))
    print(f"\nVERDICT A (BTC.D cheat sheet): {'PASS' if all(res) else 'REJECT'} (must meet the bar in both periods)")
    print(f"VERDICT B (ETH.D + ETH up -> long alts): {'PASS' if all(res_b) else 'REJECT'} (must meet the bar in both periods)")


if __name__ == "__main__":
    main()
