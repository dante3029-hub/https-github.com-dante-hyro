#!/usr/bin/env python3
"""earnings_drift.py -- post-earnings announcement drift (PEAD), S&P 100. Fixed before running (4 Dec 2026).
  data      prices: bnf_stocks.load (Yahoo, adjusted); earnings: yfinance get_earnings_dates (EPS estimate + reported)
  surprise  (reported - estimate) / |estimate|; events with no estimate or |estimate| < 0.01 skipped
  trade     surprise > +5% -> long; < -5% -> short. Entry = open of the first trading day AFTER the report date
            (so the day-0 reaction is never used, whether it reported before the open or after the close);
            exit = close 60 trading days later; 0.10% round trip
  control   the same stock, same side, 20 random entry days, same 60-day hold
  verdict   long leg and short leg separately: mean excess over control > 0 in both halves (split at the median
            event date), monthly t of the excess > 2. Also shown: return vs SPY over the same days.
  caveat    today's S&P 100 = survivors (flatters longs; the random control shares the bias)
  python3 earnings_drift.py              server (needs bnf_stocks.py beside it, internet for Yahoo)
  python3 earnings_drift.py --selftest   synthetic checks, no internet"""
import sys, math, zlib, numpy as np, pandas as pd
HOLD, RT, THR = 60, 0.0010, 0.05
def events_for(tk):
    import yfinance as yf
    try:
        e = yf.Ticker(tk).get_earnings_dates(limit=100)
    except Exception as exc:
        print(f"  skip {tk}: {exc}"); return []
    if e is None or e.empty: return []
    out = []
    for ts, row in e.iterrows():
        est, rep = row.get("EPS Estimate"), row.get("Reported EPS")
        if not (np.isfinite(est) and np.isfinite(rep)) or abs(est) < 0.01: continue
        out.append((pd.Timestamp(ts).tz_localize(None).normalize() if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts).normalize(),
                    (rep - est) / abs(est)))
    return out
def trades(d, evs, rg):
    o, c, idx = d.open.to_numpy(), d.close.to_numpy(), d.index; rows = []
    for day, sur in evs:
        if abs(sur) <= THR: continue
        side = 1 if sur > 0 else -1
        i = idx.searchsorted(day, side="right")          # first trading day strictly after the report date
        if i + HOLD >= len(c) or i < 1: continue
        r = side * (c[i + HOLD - 1] / o[i] - 1) - RT
        ctl = [side * (c[s + HOLD - 1] / o[s] - 1) - RT for s in rg.integers(1, len(c) - HOLD - 1, 20)]
        rows.append((idx[i], side, r, float(np.mean(ctl)), i))
    return rows
def report(df, spy):
    print(f"\n  Post-earnings drift, {df.tk.nunique()} stocks, {len(df)} events, {df.ts.min().date()} -> {df.ts.max().date()}\n")
    mid = df.ts.sort_values().iloc[len(df) // 2]; ok_any = False
    for s, lab in ((1, "beat > +5%  -> long 60d"), (-1, "miss < -5%  -> short 60d")):
        x = df[df.side == s].copy(); x["x"] = x.r - x.ctrl
        m = x.groupby(x.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
        h1, h2 = x.x[x.ts < mid].mean(), x.x[x.ts >= mid].mean(); ok = t > 2 and h1 > 0 and h2 > 0; ok_any |= ok
        print(f"  {lab:<26}{len(x):5d}  avg {x.r.mean()*100:+.2f}%  random same stock {x.ctrl.mean()*100:+.2f}%  excess {x.x.mean()*100:+.2f}%"
              f"  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1*100:+.2f}% / {h2*100:+.2f}%  vs SPY {x.vs_spy.mean()*100:+.2f}%  {'PASS' if ok else 'REJECT'}")
    print("  by year (long leg excess): " + "  ".join(f"{y}: {g.r.mean()*100 - g.ctrl.mean()*100:+.1f}%"
          for y, g in df[df.side == 1].groupby(df[df.side == 1].ts.dt.year)))
    return ok_any
def selftest():
    rg = np.random.default_rng(1); n = 600; idx = pd.bdate_range("2020-01-01", periods=n)
    px = 100 * np.cumprod(1 + rg.normal(0, 0.01, n)); d = pd.DataFrame({"open": px, "close": px}, index=idx)
    day = idx[100]; rows = trades(d, [(day, 0.2)], rg)
    ok1 = rows and rows[0][0] == idx[101]                                    # entry strictly after the report day
    px2 = px.copy(); px2[101:] *= 1.5; d2 = pd.DataFrame({"open": px, "close": px2}, index=idx)   # jump on day 101 close
    r2 = trades(d2, [(day, 0.2)], rg)[0][2]; ok2 = r2 > 0.3                 # long captures a jump after entry
    ok3 = not trades(d, [(day, 0.02)], rg)                                   # small surprise -> no trade
    print(f"  entry after report: {'ok' if ok1 else 'FAIL'}   captures move: {'ok' if ok2 else 'FAIL'}   threshold: {'ok' if ok3 else 'FAIL'}")
    print("  SELFTEST " + ("PASSED" if ok1 and ok2 and ok3 else "FAILED"))
if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit(0)
    import bnf_stocks as BS
    data = BS.load(BS.TICKERS); spy = BS.load(["SPY"]).get("SPY")
    rg = np.random.default_rng(zlib.crc32(b"pead")); rows = []
    for tk, d in data.items():
        for ts, side, r, ctl, i in trades(d, events_for(tk), rg):
            vs = np.nan
            if spy is not None:
                s0, s1 = spy.open.asof(ts), spy.close.asof(d.index[i + HOLD - 1])
                vs = (r + RT) - side * (s1 / s0 - 1)              # the trade's return minus SPY's, in the trade's direction
            rows.append((tk, ts, side, r, ctl, vs))
    if not rows: sys.exit("  no earnings events downloaded (Yahoo may be blocking; try again later)")
    report(pd.DataFrame(rows, columns=["tk", "ts", "side", "r", "ctrl", "vs_spy"]), spy)
