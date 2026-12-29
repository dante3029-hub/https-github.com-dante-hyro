#!/usr/bin/env python3
"""
stocks_dante_long.py -- PRE-REGISTERED (29 Dec 2026, committed before any real-data run): Dante's Supertrend system on
STOCKS, LONG ONLY, NO daily/higher-timeframe filter (Dante: "stocks go up").

RULES (daily candles; the Dante system minus the daily filter and the shorts)
  BUY    Supertrend(10,3) flips up on a closed daily candle. V1: flip-day volume > 1.5x the average of the prior 20 days.
         V2: no volume rule. Enter at the next day's open. The stock must be an S&P 500 member on the signal day.
  STOP   0.25 x ATR(10) below the Supertrend line, trailing up with the line. Hit intraday -> out at the stop (or the
         open if it gapped through).
  EXIT   Supertrend flips down on a close -> out at the next open (the "new exit").
  COSTS  0.085% per side (same as crypto; real shares at IBKR are cheaper). No funding: real shares, not perps.
  ONE trade per stock at a time.
UNIVERSE  point-in-time S&P 500, 2016-26 (same pinned membership file as stocks_book.py), split 2021-01-01.
CONTROL   stocks go up, so the bar is not "makes money" but "beats just holding": for every trade, 20 random holds of
          the SAME stock for the SAME number of days, started on random days when it was a member.
          Excess = trade return - average random hold.
BAR (2 variants)  monthly-clustered excess t >= 2.3, excess > 0 in both halves, average return > 0 in both halves.
INFO      average R, win rate, days held, % of time invested; buy-and-hold of the same members.
USAGE  python3 stocks_dante_long.py           (server, needs yfinance; downloads OHLCV for ~770 tickers into
                                               ./stock_cache_ohlcv the first time, ~10 min with rate-limit pauses)
       python3 stocks_dante_long.py --selftest  (no internet: up-drifting random walks must REJECT, trending fakes PASS)
"""
import math, os, sys, time, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
FEE = 0.00085
START, SPLIT, WARM = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-01-01"), "2014-06-01"
CACHE = "stock_cache_ohlcv"


# ------------------------------------------------------------------ data
def fetch(t):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, t.replace("/", "_") + ".csv")
    if os.path.exists(p) and time.time() - os.path.getmtime(p) < 5 * 86400:
        try:
            d = pd.read_csv(p, index_col=0, parse_dates=True); return d if len(d) else None
        except Exception:
            pass
    import yfinance as yf
    d = None
    for k in range(3):
        try:
            d = yf.download(t, start=WARM, auto_adjust=True, progress=False, threads=False); break
        except Exception as e:
            print(f"  retry {t}: {e}", flush=True); time.sleep(5 * (k + 1))
    if d is None or d.empty: return None
    if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)
    if not {"open", "high", "low", "close", "volume"} <= set(d.columns): return None
    d = d[["open", "high", "low", "close", "volume"]].astype(float).dropna()
    d = d[(d.close > 0) & (d.open > 0) & (d.high >= d.low)]
    idx = pd.DatetimeIndex(d.index); d.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    d = d[~d.index.duplicated()].sort_index()
    if len(d): d.to_csv(p)
    return d if len(d) else None


def download(tickers):
    data, misses, pauses = {}, [], 0
    for n, t in enumerate(tickers):
        y = t.replace(".", "-"); d = fetch(y)
        if d is not None and len(d) > 300: data[t] = d; misses = []
        else: misses.append(t)
        if len(misses) >= 6 and pauses < 10:
            pauses += 1
            print(f"   {len(misses)} misses in a row: Yahoo is probably rate-limiting. Pausing 90 s ({pauses}/10)...", flush=True)
            time.sleep(90)
            for m in misses:
                d = fetch(m.replace(".", "-"))
                if d is not None and len(d) > 300: data[m] = d
            misses = []
        time.sleep(0.4)
        if (n + 1) % 100 == 0: print(f"   {n+1}/{len(tickers)}  (found {len(data)})", flush=True)
    return data


# ------------------------------------------------------------------ system
def supertrend(h, l, c, n=10, m=3.0):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc))); tr[0] = h[0] - l[0]
    atr = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    hl2 = (h + l) / 2; ub = hl2 + m * atr; lb = hl2 - m * atr
    fu, fl = ub.copy(), lb.copy(); d = np.ones(len(c)); cur = 1
    for i in range(1, len(c)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if cur == 1 and c[i] < fl[i]: cur = -1
        elif cur == -1 and c[i] > fu[i]: cur = 1
        d[i] = cur
    return d, fl, atr


def trades(d, member, use_vol):
    """member: bool array aligned to d. Returns list of (signal_i, entry_i, exit_i, ret, R)."""
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(c); dirn, line, atr = supertrend(h, l, c)
    vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    out, i = [], 30
    while i < n - 2:
        flip = dirn[i] == 1 and dirn[i - 1] == -1
        if flip and member[i] and (not use_vol or (np.isfinite(vavg[i]) and v[i] > 1.5 * vavg[i])):
            e = i + 1; entry = o[e]; stop = line[i] - 0.25 * atr[i]
            if stop >= entry: i += 1; continue                       # gapped below the stop at the open: no trade
            risk = entry - stop; x, px = None, None
            for j in range(e, n):
                if l[j] <= stop: x, px = j, min(o[j], stop); break
                if dirn[j] == -1:
                    if j + 1 < n: x, px = j + 1, o[j + 1]
                    break
                stop = max(stop, line[j] - 0.25 * atr[j])
            if x is None: break                                      # still open at the end of the data
            ret = px / entry - 1 - FEE * (1 + px / entry)
            out.append((i, e, x, ret, ret * entry / risk))
            i = x; continue
        i += 1
    return out


def run(data, member_of, rg, use_vol, n_ctrl=20):
    rows, invested, total = [], 0, 0
    for t, d in data.items():
        mem = member_of(t, d.index)
        o = d.open.to_numpy(float)
        live = np.where(mem & (d.index >= START))[0]
        total += len(live)
        for si, e, x, ret, R in trades(d, mem, use_vol):
            if d.index[si] < START: continue
            hold = max(x - e, 1); invested += hold
            ok = live[live + hold < len(o)]
            if len(ok) == 0: continue
            st = rg.choice(ok, n_ctrl)
            ctrl = np.mean([o[s + hold] / o[s] - 1 - 2 * FEE for s in st])
            rows.append((d.index[e], t, ret, R, ctrl, hold))
    df = pd.DataFrame(rows, columns=["ts", "tic", "r", "R", "ctrl", "days"]).sort_values("ts")
    return df, invested / max(total, 1)


def stats(df):
    ex = (df.r - df.ctrl).groupby(df.ts.dt.to_period("M")).mean()
    t = ex.mean() / (ex.std() / math.sqrt(len(ex))) if len(ex) > 2 and ex.std() > 0 else np.nan
    a, b = df[df.ts < SPLIT], df[df.ts >= SPLIT]
    return dict(n=len(df), avg=df.r.mean(), h1=a.r.mean(), h2=b.r.mean(), ctrl=df.ctrl.mean(),
                x1=(a.r - a.ctrl).mean(), x2=(b.r - b.ctrl).mean(), t=t, R=df.R.mean(), win=(df.r > 0).mean(),
                days=df.days.median())


def verdict(s): return bool(np.isfinite(s["t"]) and s["t"] >= 2.3 and s["x1"] > 0 and s["x2"] > 0 and s["h1"] > 0 and s["h2"] > 0)


def show(tag, s, inv):
    print(f"  {tag:<24} {s['n']:6d} trades  avg {s['avg']*100:+.2f}%  halves {s['h1']*100:+.2f} / {s['h2']*100:+.2f}%  "
          f"random hold {s['ctrl']*100:+.2f}%  excess {s['x1']*100:+.2f} / {s['x2']*100:+.2f}%  t {s['t']:+.2f}  |  "
          f"{s['R']:+.3f}R  win {s['win']*100:.0f}%  {s['days']:.0f} days  invested {inv*100:.0f}% of member-days  "
          f"-> {'PASS' if verdict(s) else 'REJECT'}", flush=True)


# ------------------------------------------------------------------ selftest
def fake(kind, rg, n=3000):
    idx = pd.bdate_range("2014-06-01", periods=n)
    if kind == "drift":                                              # stocks-like: up 10%/yr, no timing edge
        r = rg.normal(0.0004, 0.018, n)
    else:                                                            # planted trends of ~120 days
        r = np.repeat(rg.choice([-1, 1], n // 120 + 1), 120)[:n] * 0.004 + rg.normal(0.0002, 0.015, n)
    c = 50 * np.exp(np.cumsum(r)); o = np.r_[50, c[:-1]] * (1 + rg.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + np.abs(rg.normal(0, 0.006, n))); l = np.minimum(o, c) * (1 - np.abs(rg.normal(0, 0.006, n)))
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=rg.lognormal(10, 0.5, n)), index=idx)


def selftest():
    ok = True
    for kind, want in (("drift", False), ("trend", True)):
        rg = np.random.default_rng(29)
        data = {f"F{i}": fake(kind, rg) for i in range(80)}
        for use_vol, tag in ((False, "V2 no volume"), (True, "V1 volume")):
            df, inv = run(data, lambda t, idx: np.ones(len(idx), bool), np.random.default_rng(3), use_vol)
            s = stats(df); show(f"fake {kind} {tag}", s, inv)
            if not use_vol: ok &= verdict(s) == want
    print("  SELFTEST", "OK" if ok else "FAILED"); return ok


def main():
    if "--selftest" in sys.argv: return 0 if selftest() else 1
    import stocks_book as SB
    SB.START = START
    cur, events = SB.membership()
    ever = sorted(set().union(*[m for _, m in events]) | cur)
    print(f"\n== DANTE SYSTEM ON STOCKS, LONG ONLY, NO DAILY FILTER (pre-registered 29 Dec 2026) ==  {START.date()} on, "
          f"split {SPLIT.date()}, fees 0.085%/side, no funding\n-- point-in-time S&P 500: {len(ever)} tickers; downloading...", flush=True)
    data = download(ever)
    ev = events + [(pd.Timestamp("2100-01-01"), None)]
    def member_of(t, idx):
        m = np.zeros(len(idx), bool)
        for (d0, mem), (d1, _) in zip(ev, ev[1:]):
            if t in mem: m |= (idx >= d0) & (idx < d1)
        return m
    print(f"  prices for {len(data)}/{len(ever)} tickers")
    rg = np.random.default_rng(2912)
    for use_vol, tag in ((True, "V1 ST flip + volume"), (False, "V2 ST flip only")):
        df, inv = run(data, member_of, rg, use_vol)
        show(tag, stats(df), inv)
        df["yr"] = df.ts.dt.year
        print("     by year (avg trade / random hold): " + "  ".join(
            f"{y} {g.r.mean()*100:+.1f}/{g.ctrl.mean()*100:+.1f}" for y, g in df.groupby("yr")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
