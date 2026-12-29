#!/usr/bin/env python3
"""
stocks_book.py -- does OUR BOOK work on stocks? (pre-registered 16 Dec 2026, committed before the first real-data run)

WHY  Dante asked whether the book was checked on the stock perps Bybit lists: Nvidia, Meta, Google, Apple, Microsoft,
     Amazon, Tesla, SpaceX, Micron, SK hynix, Sandisk, Intel, Nebius, AMD, CoreWeave, Circle. It was not: every book leg
     was built and tested on crypto only. (Earlier stock work, rows 4/7/28/29/32 of the sheet, tested other rules.)

WHAT IS TESTED (book rules unchanged, daily bars)
  TREND LEG  per stock, the average of three systems: SMA 10/40 sign; Supertrend(10,3) when it agrees with 3-bar swing
             structure; Turtle S2 (55/20 breakout, 2N stop). Long and short. Weights = leg / sum|leg| (gross 1), decided
             at the close and held the next day. Indicator code copied verbatim from mom_agree.py.
  MOMENTUM   rank by 21-bar return; long the top k, short the bottom k; 7 staggered slices of 0.5/k per name per side.
             k = 6 on the S&P 500 (the book rule); k = 3 on Dante's list (only ~15 names).
  NOT TESTED Dante 4h/8h/12h (needs 24/7 intraday history: stocks trade 6.5 h a day and Bybit's stock perps only started
             in Apr 2026); funding carry (no funding history). SpaceX: no trustworthy price history.
COSTS  0.085% per side on turnover. Funding at Bybit's standard perp rate (0.01% per 8 h): longs pay 0.03% per calendar
       day held, shorts receive it (an assumption: the stock perps' own funding history is too short to measure).
UNIVERSES
  FAIR  point-in-time S&P 500 since 2010 (fja05680/sp500, the same pinned file as stocks_pit.py): a stock counts only on
        days it was a member. This is the test that decides, because nobody picked these stocks with hindsight.
  LIST  Dante's names (US listings; SK hynix = the Seoul listing 000660.KS because the US ADR only began in Jul 2026;
        Sandisk, Nebius, CoreWeave and Circle only from their 2024-25 listings). Picked with hindsight (this decade's
        winners), which flatters any long or trend rule: shown, but it cannot pass on its own.
CONTROLS  trend: each stock's own leg series circularly shifted by a random offset (keeps how often it is long or short,
          breaks the timing), 100 draws. momentum: k random longs and k random shorts each day, 100 draws.
PRE-REGISTERED VERDICT  (amended 16 Dec at Dante's request, still before any real-data run: the default run is his list
          only.) A leg PASSES on the list if its excess over its control has monthly t > 2.0 and is > 0 in both halves
          (split 2018-01-01). The list was picked with hindsight, so a list pass is weaker proof than an S&P pass.
          With --sp500 (the original design): a leg works on stocks if, on FAIR, its excess has monthly t > 2.0 and is
          > 0 in both halves; usable on the list only if it ALSO has excess > 0 on LIST.
INFO (no verdict)  raw Sharpe with and without funding; buy-and-hold (equal-weight LIST, SPY); trend leg with the shorts
          removed; each LIST stock's own trend result.
USAGE  python3 stocks_book.py             server; needs yfinance (pip install yfinance) and internet; Dante's list only
                                          (~1 min); prices cached in ./stock_cache for 3 days
       python3 stocks_book.py --sp500     also the point-in-time S&P 500 check (~870 tickers, 15-25 min the first time)
       python3 stocks_book.py --sp500 --last10   AMENDED 29 Dec 2026 (Dante, before any --sp500 run): 2016-26 only,
                                          split 2021-01-01 (same rules, same pass bar)
       python3 stocks_book.py --selftest  no internet: random walks must REJECT, trending fake prices must PASS the trend leg
"""
import io
import math
import os
import sys
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
FEE = 0.00085
FUND = 0.0003                      # per calendar day, paid by longs (0.01% per 8 h)
START, SPLIT = pd.Timestamp("2010-01-01"), pd.Timestamp("2018-01-01")
if "--last10" in sys.argv:          # amendment 29 Dec 2026 (Dante), before any --sp500 run: last 10 years only
    START, SPLIT = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-01-01")
WARM = "2008-06-01"
NDRAW = 100
CACHE = "stock_cache"
PIT_URL = ("https://raw.githubusercontent.com/fja05680/sp500/a2430f2af0c79ddf0748e91de11bdeb1616ab5a7/"
           "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
LIST = {"NVDA": None, "META": None, "GOOGL": None, "AAPL": None, "MSFT": None, "AMZN": None, "TSLA": None,
        "MU": None, "INTC": None, "AMD": None, "000660.KS": None,
        "SNDK": "2025-02-24", "NBIS": "2024-10-21", "CRWV": "2025-03-28", "CRCL": "2025-06-05"}
LABEL = {"000660.KS": "SKHYNIX", "GOOGL": "GOOGLE"}


# ============================================================ indicators: copied verbatim from mom_agree.py
def supertrend_dir(h, l, c, n=10, m=3.0):
    T = len(c); d = np.full(T, np.nan); pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, abs(h - pc), abs(l - pc)]), axis=0)
    a = np.nan; upp = dnp = np.nan; dirp = 1.0; cnt = 0
    for i in range(T):
        if not (np.isfinite(h[i]) and np.isfinite(c[i])): continue
        cnt += 1; a = tr[i] if not np.isfinite(a) else (a * (n - 1) + tr[i]) / n
        if cnt < n: continue
        hl2 = (h[i] + l[i]) / 2; up, dn = hl2 - m * a, hl2 + m * a
        if np.isfinite(upp) and np.isfinite(pc[i]):
            up = max(up, upp) if pc[i] > upp else up
            dn = min(dn, dnp) if pc[i] < dnp else dn
            dirp = 1.0 if (dirp < 0 and c[i] > dnp) else (-1.0 if (dirp > 0 and c[i] < upp) else dirp)
        upp, dnp = up, dn; d[i] = dirp
    return d


def structure(h, l, c, k=3):
    n = len(c); pend_h, pend_l = {}, {}
    for i in range(k, n - k):
        if h[i] == np.nanmax(h[i - k:i + k + 1]): pend_h.setdefault(i + k, h[i])
        if l[i] == np.nanmin(l[i - k:i + k + 1]): pend_l.setdefault(i + k, l[i])
    sh = sl = np.nan; out = np.full(n, np.nan); s = np.nan
    for t in range(n):
        if np.isfinite(sh) and c[t] > sh: s = 1.0
        elif np.isfinite(sl) and c[t] < sl: s = -1.0
        out[t] = s
        if t in pend_h: sh = pend_h[t]
        if t in pend_l: sl = pend_l[t]
    return out


def turtle(h, l, c):
    T = len(c); pos = np.full(T, np.nan)
    hiE = pd.Series(h).rolling(55).max().shift(1).to_numpy(); loE = pd.Series(l).rolling(55).min().shift(1).to_numpy()
    hiX = pd.Series(h).rolling(20).max().shift(1).to_numpy(); loX = pd.Series(l).rolling(20).min().shift(1).to_numpy()
    pc = np.r_[np.nan, c[:-1]]; tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    N = pd.Series(tr).rolling(20).mean().to_numpy(); p, e, en = 0.0, np.nan, np.nan
    for t in range(T):
        if not (np.isfinite(c[t]) and np.isfinite(hiE[t]) and np.isfinite(N[t])): continue
        if p > 0 and (c[t] < loX[t] or c[t] < e - 2 * en): p = 0.0
        elif p < 0 and (c[t] > hiX[t] or c[t] > e + 2 * en): p = 0.0
        if p == 0:
            if c[t] > hiE[t]: p, e, en = 1.0, c[t], N[t]
            elif c[t] < loE[t]: p, e, en = -1.0, c[t], N[t]
        pos[t] = p
    return pos


def leg_of(d: pd.DataFrame) -> pd.Series:
    """trend leg (-1..1) per bar, known at that bar's close: mean of 10/40, ST+structure, Turtle S2 (as mom_agree.py)."""
    h, l, c = (d[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    cs = pd.Series(c)
    t1040 = np.sign(cs.rolling(10).mean() - cs.rolling(40).mean()).to_numpy()
    st, ms = supertrend_dir(h, l, c), structure(h, l, c)
    sts = np.where(np.isnan(ms), np.nan, np.where(st == ms, st, 0.0))
    tu = turtle(h, l, c)
    with np.errstate(all="ignore"):
        leg = np.nanmean(np.vstack([t1040, sts, tu]), axis=0)
    return pd.Series(leg, index=d.index)


# ============================================================ data
def yahoo(t: str) -> str:
    return t if t.endswith(".KS") else t.replace(".", "-")


def fetch(t: str):
    """daily high/low/close from Yahoo (split/dividend adjusted), cached 3 days. None if Yahoo has nothing."""
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, t.replace("/", "_") + ".csv")
    if os.path.exists(p) and time.time() - os.path.getmtime(p) < 3 * 86400:
        try:
            d = pd.read_csv(p, index_col=0, parse_dates=True)
            return d if len(d) else None
        except Exception:
            pass
    import yfinance as yf
    d = None
    for attempt in range(3):
        try:
            d = yf.download(t, start=WARM, auto_adjust=True, progress=False, threads=False)
            break
        except Exception as e:                                   # rate limit / network: back off and retry
            print(f"  retry {t}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    if d is None or d.empty:
        return None
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)
    if not {"high", "low", "close"} <= set(d.columns):
        return None
    d = d[["high", "low", "close"]].astype(float).dropna()
    d = d[(d.close > 0) & (d.high >= d.low)]
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    d.index = idx.normalize()
    d = d[~d.index.duplicated()].sort_index()
    if len(d):
        d.to_csv(p)
    return d if len(d) else None


def membership():
    """point-in-time S&P 500 membership (copied from stocks_pit.py, same pinned file)."""
    raw = urllib.request.urlopen(urllib.request.Request(PIT_URL, headers={"User-Agent": "research script"}), timeout=60).read()
    df = pd.read_csv(io.BytesIO(raw)); df["date"] = pd.to_datetime(df["date"])
    df = df[df.date >= START - pd.Timedelta(days=400)].sort_values("date")
    events = [(d, set(str(t).split(","))) for d, t in zip(df.date, df.tickers)]
    return events[-1][1], events


def mask_for(events, days, tickers):
    M = pd.DataFrame(False, index=days, columns=tickers); ev = events + [(pd.Timestamp("2100-01-01"), None)]
    for (d0, mem), (d1, _) in zip(ev, ev[1:]):
        rows = (days >= d0) & (days < d1)
        cols = [t for t in tickers if t in mem]
        if rows.any() and cols:
            M.loc[rows, cols] = True
    return M


def panel(data: dict, days: pd.DatetimeIndex):
    """trend legs and closes on one calendar. Each stock's leg is computed on its own bars, then carried to the
    calendar (a stock that does not trade on a calendar day keeps its last close and leg, at most 5 days)."""
    legs, closes = {}, {}
    for t, d in data.items():
        legs[t] = leg_of(d).reindex(days, method="ffill", limit=5)
        closes[t] = d.close.reindex(days, method="ffill", limit=5)
    L = pd.DataFrame(legs, index=days)
    C = pd.DataFrame(closes, index=days)
    R = C.pct_change(fill_method=None).clip(-0.9, 3.0)
    cal = pd.Series(days, index=days).diff().dt.days.fillna(1.0)
    return L, C, R, cal


# ============================================================ books
def pnl(w, R, cal, fund=True):
    """daily return of weights w decided at close t and held over t+1: price - fees - funding (longs pay)."""
    ws = w.shift(1).fillna(0.0)
    out = (ws * R.fillna(0.0)).sum(axis=1) - ws.diff().abs().sum(axis=1) * FEE
    if fund:
        out = out - ws.sum(axis=1) * FUND * cal
    return out


def trend_w(L, mask=None, longonly=False):
    X = L if mask is None else L.where(mask)
    g = X.abs().sum(axis=1)
    if longonly:
        X = X.clip(lower=0)
    return X.div(g.where(g > 0), axis=0).fillna(0.0)


def shifted(L, rg):
    """control: each stock's leg rolled by a random offset inside its own data range."""
    A = L.to_numpy(); out = np.full(A.shape, np.nan)
    for j in range(A.shape[1]):
        v = np.flatnonzero(np.isfinite(A[:, j]))
        if len(v) < 40:
            continue
        a, b = v[0], v[-1] + 1; seg = A[a:b, j]; n = len(seg); lo = min(252, n // 4)
        k = int(rg.integers(lo, n - lo)) if n - lo > lo else n // 2
        out[a:b, j] = np.roll(seg, k)
    return pd.DataFrame(out, index=L.index, columns=L.columns)


def mom_w(C, k, mask=None, rg=None):
    mom = C / C.shift(21) - 1
    if mask is not None:
        mom = mom.where(mask)
    cnt = mom.notna().sum(axis=1)
    sc = mom if rg is None else pd.DataFrame(rg.random(mom.shape), index=mom.index, columns=mom.columns).where(mom.notna())
    rk = sc.rank(axis=1, ascending=False)
    s = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    s[rk.le(k)] = 1.0
    s[rk.gt(cnt.values[:, None] - k) & sc.notna()] = -1.0
    s[cnt < 2 * k] = 0.0
    return s.rolling(7, min_periods=1).sum() / 7 * (0.5 / k)


# ============================================================ stats
def sh(r):
    r = r.dropna()
    return float(r.mean() / r.std() * math.sqrt(252)) if len(r) > 2 and r.std() > 0 else 0.0


def monthly(r):
    try:
        return r.resample("ME").sum()
    except ValueError:
        return r.resample("M").sum()


def tmon(r):
    m = monthly(r.dropna()); m = m[m != 0]
    return float(m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))) if len(m) > 2 and m.std() > 0 else 0.0


def ddn(r):
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def evaluate(label, real, ctl, real_nofund, split):
    """prints one line; returns (passes_fair_bar, excess Sharpe whole period)."""
    ex = real - ctl
    h1, h2 = sh(ex[ex.index < split]), sh(ex[ex.index >= split]); t = tmon(ex)
    ok = t > 2.0 and h1 > 0 and h2 > 0
    print(f"  {label:<20} Sharpe {sh(real):5.2f} (no funding {sh(real_nofund):5.2f})  {real.mean()*25200:+6.1f}%/yr  "
          f"worst DD {ddn(real)*100:6.1f}%  | vs control: {ex.mean()*25200:+5.1f}%/yr, halves {h1:+.2f} / {h2:+.2f}, "
          f"t {t:+.2f}  {'PASS' if ok else 'REJECT'}", flush=True)
    return ok, sh(ex)


def run_universe(name, L, C, R, cal, mask, k, rg, ndraw, split, info_list=False):
    keep = L.index >= START
    res = {}
    # trend leg
    w = trend_w(L, mask)
    real = pnl(w, R, cal)[keep]; real0 = pnl(w, R, cal, fund=False)[keep]
    ctl = pd.concat([pnl(trend_w(shifted(L, rg), mask), R, cal)[keep] for _ in range(ndraw)], axis=1).mean(axis=1)
    res["trend"] = evaluate("TREND LEG", real, ctl, real0, split)
    tl_real = real
    # momentum
    w = mom_w(C, k, mask)
    real = pnl(w, R, cal)[keep]; real0 = pnl(w, R, cal, fund=False)[keep]
    ctl = pd.concat([pnl(mom_w(C, k, mask, rg), R, cal)[keep] for _ in range(ndraw)], axis=1).mean(axis=1)
    res["momentum"] = evaluate(f"MOMENTUM {k}/{k}", real, ctl, real0, split)
    # info
    lo = pnl(trend_w(L, mask, longonly=True), R, cal)[keep]
    elig = (C.notna() if mask is None else (mask & C.notna())).astype(float)
    bh = pnl(elig.div(elig.sum(axis=1).where(elig.sum(axis=1) > 0), axis=0).fillna(0.0), R, cal, fund=False)[keep]
    print(f"  info: trend leg with shorts removed Sharpe {sh(lo):.2f} ({lo.mean()*25200:+.1f}%/yr) | buy-and-hold equal "
          f"weight Sharpe {sh(bh):.2f} ({bh.mean()*25200:+.1f}%/yr, worst DD {ddn(bh)*100:.0f}%) | corr trend vs hold "
          f"{tl_real.corr(bh):+.2f}")
    print("  info by year, trend leg: " + "  ".join(f"{y} {g.sum()*100:+.0f}%" for y, g in tl_real.groupby(tl_real.index.year)))
    if info_list:
        cells = []
        for t in L.columns:
            r = pnl(L[[t]].fillna(0.0), R[[t]], cal)[keep]
            r = r[r != 0]
            if len(r) > 20:
                cells.append(f"{LABEL.get(t, t)} {sh(r):+.2f} (from {r.index[0]:%Y-%m})")
        print("  info, each stock's own trend leg Sharpe: " + ", ".join(cells))
    return res


# ============================================================ selftest data
def fake(n_names, days, trending, rg):
    out = {}
    for j in range(n_names):
        T = len(days)
        if trending:                                      # persistent drift regimes (~60-day spells): a trend rule should win
            sw = rg.random(T) < 1 / 60; reg = np.cumsum(sw) % 2 * 2 - 1
            r = 0.004 * reg + rg.normal(0, 0.02, T)
        else:
            r = rg.normal(0, 0.02, T)
        c = 50 * np.exp(np.cumsum(r)); rng = np.abs(rg.normal(0, 0.012, T)) * c
        start = int(rg.integers(0, T // 3)) if j % 4 == 0 else 0
        d = pd.DataFrame({"high": c + rng, "low": c - rng, "close": c}, index=days).iloc[start:]
        out[f"S{j:03d}"] = d
    return out


def main() -> int:
    if "--selftest" in sys.argv:
        days = pd.bdate_range(WARM, "2026-12-15")
        for lab, trending in (("RANDOM WALK: both legs must REJECT", False), ("TRENDING FAKE PRICES: trend leg must PASS", True)):
            rg = np.random.default_rng(16)
            data = fake(60, days, trending, rg)
            L, C, R, cal = panel(data, days)
            M = pd.DataFrame(True, index=days, columns=L.columns)           # a third of names join late / leave early
            for j in range(0, L.shape[1], 3):
                a = int(rg.integers(0, len(days) // 2)); b = min(len(days), a + 500 + int(rg.integers(0, len(days))))
                M.iloc[:a, j] = False; M.iloc[b:, j] = False
            print(f"\n== SELFTEST, {lab} ==")
            run_universe("fake", L, C, R, cal, M, 6, rg, 20, SPLIT)
        return 0

    rg = np.random.default_rng(1612)
    spy = fetch("SPY")
    if spy is None:
        print("Could not download SPY from Yahoo. Check internet / pip install yfinance, then run again.")
        return 1
    days = spy.index
    print(f"\n== OUR BOOK ON STOCKS (pre-registered 16 Dec 2026) ==  {START.date()} -> {days[-1].date()}, fees 0.085%/side, "
          f"funding 0.03%/day paid by longs")
    sh_spy = sh(spy.close.pct_change()[days >= START])
    print(f"  SPY buy-and-hold Sharpe {sh_spy:.2f}")

    # ---------------- FAIR: point-in-time S&P 500 (only with --sp500)
    fair = None
    if "--sp500" in sys.argv:
        cur, events = membership()
        ever = sorted(set().union(*[m for _, m in events]) | cur)
        print(f"\n-- FAIR: point-in-time S&P 500 ({len(ever)} tickers ever a member since {START.year}); downloading...", flush=True)
        data, misses, pauses = {}, [], 0
        for n, t in enumerate(ever):
            d = fetch(yahoo(t))
            if d is not None and len(d) > 60:
                data[t] = d; misses = []
            else:
                misses.append(t)
            # Yahoo answers a rate limit with "possibly delisted" for every ticker, live ones included. 6 misses in a
            # row is very unlikely from real delistings, so pause and retry those before going on (max 10 pauses).
            if len(misses) >= 6 and pauses < 10:
                pauses += 1
                print(f"   {len(misses)} misses in a row: Yahoo is probably rate-limiting. Pausing 90 s ({pauses}/10)...", flush=True)
                time.sleep(90)
                for m in misses:
                    d = fetch(yahoo(m))
                    if d is not None and len(d) > 60:
                        data[m] = d
                misses = []
            time.sleep(0.4)                                      # gentle pace: ~870 tickers in ~6 min
            if (n + 1) % 100 == 0:
                print(f"   {n+1}/{len(ever)}  (found {len(data)})", flush=True)
        L, C, R, cal = panel(data, days)
        M = mask_for(events, days, list(L.columns))
        full = mask_for(events, days, ever)
        cov = M.values.sum() / max(full.values.sum(), 1)
        print(f"  prices for {len(data)}/{len(ever)} tickers, member-day coverage {cov*100:.1f}% (missing = mostly long-delisted)")
        fair = run_universe("FAIR", L, C, R, cal, M, 6, rg, NDRAW, SPLIT)
        del L, C, R, M, full, data

    # ---------------- LIST: Dante's names
    print("\n-- LIST: your names (SpaceX skipped: no trustworthy price history)", flush=True)
    data, missing = {}, []
    for t, frm in LIST.items():
        d = fetch(t)
        if d is not None and frm:
            d = d[d.index >= pd.Timestamp(frm)]
        if d is None or len(d) < 60:
            missing.append(t); continue
        data[t] = d
    print("  from: " + ", ".join(f"{LABEL.get(t, t)} {d.index[0]:%Y-%m}" for t, d in data.items())
          + (f" | missing: {', '.join(missing)}" if missing else ""))
    L, C, R, cal = panel(data, days)
    lst = run_universe("LIST", L, C, R, cal, None, 3, rg, NDRAW, SPLIT, info_list=True)

    print("\n  PRE-REGISTERED VERDICT")
    for leg in ("trend", "momentum"):
        if fair is None:
            v = "PASS on your list (picked with hindsight: weaker proof than a broad-market pass)" if lst[leg][0] else "REJECT on your list"
        else:
            okf = fair[leg][0]; exl = lst[leg][1]
            v = ("WORKS on stocks" + (" and usable on your list" if exl > 0 else ", but not on your list")) if okf else "does NOT work on stocks"
        print(f"    {leg:<9} {v}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
