#!/usr/bin/env python3
"""
stocks_dip.py -- PRE-REGISTERED (29 Dec 2026, committed before any real-data run): BUY THE DIP on S&P 500 stocks,
long only. Built for what the trend tests showed: stocks rise slowly and their big up-days come right after drops.

RULES (daily candles, signal on the close, buy at the NEXT open, sell at the next open after the exit signal)
  D1  RSI(2) < 10 and close above its 200-day average (a short sharp dip inside an uptrend). Exit: close > 5-day average.
  D2  3 down closes in a row and close above its 200-day average. Exit: close > 5-day average.
  Both: also exit after 10 trading days if the bounce has not come (time stop). No price stop (dip-buys need room;
  the time stop caps the hold). One trade per stock at a time. Stock must be an S&P 500 member on the signal day.
COSTS  decided at 0.05% per side (IBKR shares: commission + spread); also shown at 0.085% (our crypto cost).
UNIVERSE  point-in-time S&P 500, 2016-26 (stocks_book.py membership; prices cached by stock_cache_util), split 2021.
CONTROL   20 random holds of the SAME stock for the SAME number of days, started on random member days.
BAR (2 rules)  at 0.05%/side: monthly-clustered excess t >= 2.3, excess > 0 in both halves, avg return > 0 in both.
NOTE  An earlier dip-buy (BNF, 10% below SMA25, sheet row 4) faded once survivorship was removed. Same data caveat
      here: ~22% of member-days have no Yahoo prices (mostly bought out / delisted names).
USAGE  python3 stocks_dip.py   (server; reuses ./stock_cache_ohlcv)    python3 stocks_dip.py --selftest
"""
import math, sys
import numpy as np, pandas as pd
import stocks_dante_long as L

START, SPLIT = L.START, L.SPLIT
FEES = (0.0005, 0.00085)


def rsi2(c):
    ch = np.diff(c, prepend=c[0])
    up = pd.Series(np.where(ch > 0, ch, 0.0)).ewm(alpha=1 / 2, adjust=False).mean().to_numpy()
    dn = pd.Series(np.where(ch < 0, -ch, 0.0)).ewm(alpha=1 / 2, adjust=False).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 - 100 / (1 + up / dn)
    return np.where(dn == 0, 100.0, r)


def trades(d, member, rule):
    o, c = d.open.to_numpy(float), d.close.to_numpy(float); n = len(c)
    s200 = pd.Series(c).rolling(200).mean().to_numpy(); s5 = pd.Series(c).rolling(5).mean().to_numpy()
    if rule == "D1":
        sig = (rsi2(c) < 10) & (c > s200)
    else:
        dn = np.r_[False, c[1:] < c[:-1]]
        sig = dn & np.r_[False, dn[:-1]] & np.r_[False, False, dn[:-2]] & (c > s200)
    out, i = [], 210
    while i < n - 2:
        if sig[i] and member[i]:
            e = i + 1; x = None
            for j in range(e, min(n - 1, e + 10)):
                if c[j] > s5[j] or j == e + 9:
                    x = j + 1; break
            if x is None or x >= n: break
            out.append((i, e, x)); i = x; continue
        i += 1
    return out


def run(data, member_of, rg, rule, n_ctrl=20):
    rows = {f: [] for f in FEES}
    for t, d in data.items():
        mem = member_of(t, d.index); o = d.open.to_numpy(float)
        live = np.where(mem & (d.index >= START))[0]
        for si, e, x in trades(d, mem, rule):
            if d.index[si] < START: continue
            hold = x - e; ok = live[live + hold < len(o)]
            if len(ok) == 0: continue
            st = rg.choice(ok, n_ctrl); gross = o[x] / o[e] - 1
            ctrl_g = np.mean([o[s + hold] / o[s] - 1 for s in st])
            for f in FEES:
                rows[f].append((d.index[e], t, gross - 2 * f, ctrl_g - 2 * f, hold))
    return {f: pd.DataFrame(r, columns=["ts", "tic", "r", "ctrl", "days"]).sort_values("ts") for f, r in rows.items()}


def stats(df):
    ex = (df.r - df.ctrl).groupby(df.ts.dt.to_period("M")).mean()
    t = ex.mean() / (ex.std() / math.sqrt(len(ex))) if len(ex) > 2 and ex.std() > 0 else np.nan
    a, b = df[df.ts < SPLIT], df[df.ts >= SPLIT]
    return dict(n=len(df), avg=df.r.mean(), h1=a.r.mean(), h2=b.r.mean(), ctrl=df.ctrl.mean(),
                x1=(a.r - a.ctrl).mean(), x2=(b.r - b.ctrl).mean(), t=t, win=(df.r > 0).mean(), days=df.days.mean())


def verdict(s): return bool(np.isfinite(s["t"]) and s["t"] >= 2.3 and s["x1"] > 0 and s["x2"] > 0 and s["h1"] > 0 and s["h2"] > 0)


def show(tag, s, decides):
    print(f"  {tag:<30} {s['n']:6d} trades  avg {s['avg']*100:+.2f}%  halves {s['h1']*100:+.2f} / {s['h2']*100:+.2f}%  "
          f"random hold {s['ctrl']*100:+.2f}%  excess {s['x1']*100:+.2f} / {s['x2']*100:+.2f}%  t {s['t']:+.2f}  "
          f"win {s['win']*100:.0f}%  {s['days']:.1f} days" + (f"  -> {'PASS' if verdict(s) else 'REJECT'}" if decides else "  (info)"),
          flush=True)


def fake(kind, rg, n=3000):
    idx = pd.bdate_range("2014-06-01", periods=n)
    e = rg.normal(0, 0.015, n)
    r = 0.0004 + (e - 0.45 * np.r_[0.0, e[:-1]] if kind == "revert" else e)    # planted bounce-back vs pure drift
    c = 50 * np.exp(np.cumsum(r)); o = c * (1 + rg.normal(0, 0.001, n))          # open ~ prior close (small gap)
    o = np.r_[50, c[:-1]] * (1 + rg.normal(0, 0.001, n))
    return pd.DataFrame(dict(open=o, high=np.maximum(o, c) * 1.003, low=np.minimum(o, c) * 0.997, close=c, volume=1e6), index=idx)


def selftest():
    ok = True
    for kind, want in (("drift", False), ("revert", True)):
        rg = np.random.default_rng(31); data = {f"F{i}": fake(kind, rg) for i in range(80)}
        for rule in ("D1", "D2"):
            s = stats(run(data, lambda t, idx: np.ones(len(idx), bool), np.random.default_rng(5), rule)[0.0005])
            show(f"fake {kind} {rule}", s, True); ok &= verdict(s) == want
    print("  SELFTEST", "OK" if ok else "FAILED"); return ok


def main():
    if "--selftest" in sys.argv: return 0 if selftest() else 1
    import stocks_book as SB
    SB.START = START
    cur, events = SB.membership(); ever = sorted(set().union(*[m for _, m in events]) | cur)
    print(f"\n== BUY THE DIP ON S&P 500 STOCKS (pre-registered 29 Dec 2026) ==  {START.date()} on, split {SPLIT.date()}", flush=True)
    data = L.download(ever)
    ev = events + [(pd.Timestamp("2100-01-01"), None)]
    def member_of(t, idx):
        m = np.zeros(len(idx), bool)
        for (d0, mem), (d1, _) in zip(ev, ev[1:]):
            if t in mem: m |= (idx >= d0) & (idx < d1)
        return m
    print(f"  prices for {len(data)}/{len(ever)} tickers")
    rg = np.random.default_rng(2913)
    for rule, tag in (("D1", "D1 RSI(2) < 10, above 200d"), ("D2", "D2 3 down days, above 200d")):
        res = run(data, member_of, rg, rule)
        show(tag + " @0.05%", stats(res[0.0005]), True)
        show(tag + " @0.085%", stats(res[0.00085]), False)
        df = res[0.0005]; df["yr"] = df.ts.dt.year
        print("     by year @0.05% (avg trade / random hold): " + "  ".join(
            f"{y} {g.r.mean()*100:+.2f}/{g.ctrl.mean()*100:+.2f}" for y, g in df.groupby("yr")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
