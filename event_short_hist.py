#!/usr/bin/env python3
"""
event_short_hist.py -- EVENT-SHORT SLEEVE backtest (Dante's brief, 7 Dec 2026). Runs on the server.

Self-contained: numpy + pandas + the standard library. Downloads Binance USDT-M public archives
(data.binance.vision, delisted contracts included) into ~/binance_hist, and Binance announcement
titles + publish timestamps from Binance's public CMS feed (cached to ~/binance_hist/announcements.csv;
if binance.com is unreachable, pass --announcements FILE with columns ts_ms,title).

SUB-STRATEGIES (exactly as briefed)
  A  token unlocks       needs --unlocks FILE (CSV: unlock_date, symbol, category, pct_circulating,
                         public_date). Team/investor cliff unlocks >= 5% of circulating supply.
                         Short at the daily close 30 days before the unlock (only if public_date <= then),
                         exit at the daily close 14 days after; stop: daily close >= entry + 2 x ATR14.
                         Size: 2 x ATR14 move = 0.5% of equity.  Skipped if no file is given.
  B  Monitoring Tag      short the perp at the close of the first 1-minute candle after the announcement
                         timestamp; exit 30 days later at the daily close, or at the daily close 1 day
                         after a delisting notice for that token, whichever is first. No price stop
                         (robustness variant: daily close >= entry + 2 x ATR14). Size: 2 x ATR14 = 0.5%.
  C  new perp listings   (ATR on day 3 = Wilder average of the true ranges available, >= 3 days)
                         short at the daily close of day 3 after the perp's first trading day; exit 90
                         days later, or at the daily close where cumulative funding PAID by the short
                         passes 3% of notional. Half size: 2 x ATR14 = 0.25% (robustness: + the ATR stop).
ALL: BTC hedge = long BTC perp at the coin's 90-day daily beta before entry (1.0 if < 90 days); results
     reported with and without the hedge. Fees 0.05% per side on every leg; real funding on both legs.
     One position per coin; at most 5 events open at once (sleeve-wide). Equity fixed at 1.0 (no compounding).
BENCHMARK: Dante's Supertrend book: 4h Supertrend(10,3) flip on close + daily Supertrend(10,3) agrees +
     flip volume > 1.5x prior 20-candle average + Choppiness(14) < 55; stop at line -/+ 0.25 ATR(10),
     trailing; 50% at 1.5R then break-even; rest trails Supertrend(10,2) flip; exit all on main flip
     against; 1% risk per trade; 25 liquid coins; marked to market at each 4h close.
PERIODS: judge 2023-01-01 -> 2026-11-30 (default); --sanity runs 2021-01-01 -> 2022-12-31.
PASS BAR (2023-26): hedged PF >= 1.3 with >= 30 events per sub-strategy; profitable >= 3 of 4 years;
     weekly correlation with the Supertrend book <= 0.3; adding the sleeve raises the book's Sharpe, or
     cuts its max drawdown without lowering Sharpe.

USAGE
  python3 event_short_hist.py                       # B + C (+ A if --unlocks) + benchmark, 2023-26
  python3 event_short_hist.py --unlocks unlocks.csv
  python3 event_short_hist.py --sanity              # 2021-22 sanity check
  python3 event_short_hist.py --selftest            # offline, synthetic data
First run downloads a lot of small files (daily candles for every USDT-M perp since 2022 + funding +
1-minute candles on event days): expect 30-90 minutes on a 1-vCPU droplet. Re-runs use the cache.
"""
import argparse, concurrent.futures as cf, csv, io, json, math, os, re, sys, time, zipfile
import urllib.error, urllib.request, xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd

ARCH = "https://data.binance.vision/data/futures/um"
S3_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
CMS = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
CACHE = os.path.expanduser("~/binance_hist")
FEE = 0.0005
MAX_OPEN = 5
BOOK_COINS = """BTC ETH BNB SOL XRP ADA DOGE AVAX DOT LINK LTC BCH TRX ATOM NEAR FIL APT ARB OP INJ UNI AAVE ETC SAND SUI""".split()
UA = {"User-Agent": "Mozilla/5.0 (research backtest)"}


# ============================================================================ downloads
def http_get(url, tries=4, timeout=30):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            print(f"  HTTP {e.code} {url} (try {k+1})", flush=True)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"  network error {url}: {e} (try {k+1})", flush=True)
        time.sleep(2 * (k + 1))
    return None


def cached(url, path):
    """download once; a '.404' marker remembers files that don't exist."""
    if os.path.exists(path):
        return path
    if os.path.exists(path + ".404"):
        return None
    data = http_get(url)
    if data is None:
        open(path + ".404", "w").close()
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)
    return path


def read_zip_csv(path, ncols):
    try:
        with zipfile.ZipFile(path) as z:
            raw = z.read(z.namelist()[0])
        df = pd.read_csv(io.BytesIO(raw), header=None)
        if not str(df.iloc[0, 0]).replace(".", "").replace("-", "").isdigit():
            df = df.iloc[1:]
        return df.iloc[:, :ncols]
    except Exception as e:
        print(f"  bad file {path}: {e}", flush=True)
        return None


def list_symbols():
    """every USDT-M perpetual that ever had a daily-kline archive (delisted ones included)."""
    p = os.path.join(CACHE, "um_symbols.txt")
    if os.path.exists(p):
        return open(p).read().split()
    syms, marker = [], ""
    while True:
        url = f"{S3_LIST}?delimiter=/&prefix=data/futures/um/monthly/klines/" + (f"&marker={marker}" if marker else "")
        data = http_get(url)
        if data is None:
            raise RuntimeError("cannot list the Binance archive bucket")
        root = ET.fromstring(data)
        ns = {"s3": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
        pref = root.findall("s3:CommonPrefixes/s3:Prefix", ns) if ns else root.findall("CommonPrefixes/Prefix")
        got = [x.text.rstrip("/").split("/")[-1] for x in pref]
        syms += got
        trunc = root.find("s3:IsTruncated", ns) if ns else root.find("IsTruncated")
        nxt = root.find("s3:NextMarker", ns) if ns else root.find("NextMarker")
        if trunc is None or trunc.text != "true" or not got:
            break
        marker = nxt.text if nxt is not None else (f"data/futures/um/monthly/klines/{got[-1]}/")
    syms = sorted(s for s in set(syms) if s.endswith("USDT") and "_" not in s)
    os.makedirs(CACHE, exist_ok=True)
    open(p, "w").write("\n".join(syms))
    return syms


def months(a, b):
    y, m = a.year, a.month
    while (y, m) <= (b.year, b.month):
        yield f"{y}-{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


def daily_klines(sym, a, b):
    parts = []
    for ym in months(a, b):
        p = cached(f"{ARCH}/monthly/klines/{sym}/1d/{sym}-1d-{ym}.zip", os.path.join(CACHE, "1d", sym, f"{ym}.zip"))
        if p:
            df = read_zip_csv(p, 6)
            if df is not None:
                parts.append(df)
    if not parts:
        return None
    d = pd.concat(parts).astype(float)
    d.columns = ["t", "open", "high", "low", "close", "volume"]
    d.index = pd.to_datetime(d.t.astype("int64"), unit="ms"); d = d[~d.index.duplicated()].sort_index()
    d = d[["open", "high", "low", "close", "volume"]]
    return d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]


def bars_4h(sym, a, b):
    parts = []
    for ym in months(a, b):
        p = cached(f"{ARCH}/monthly/klines/{sym}/4h/{sym}-4h-{ym}.zip", os.path.join(CACHE, "4h", sym, f"{ym}.zip"))
        if p:
            df = read_zip_csv(p, 6)
            if df is not None:
                parts.append(df)
    if not parts:
        return None
    d = pd.concat(parts).astype(float)
    d.columns = ["t", "open", "high", "low", "close", "volume"]
    d.index = pd.to_datetime(d.t.astype("int64"), unit="ms"); d = d[~d.index.duplicated()].sort_index()
    return d[["open", "high", "low", "close", "volume"]]


def funding(sym, a, b):
    """daily sum of funding rates (positive = longs pay shorts)."""
    parts = []
    for ym in months(a, b):
        p = cached(f"{ARCH}/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip", os.path.join(CACHE, "fund", sym, f"{ym}.zip"))
        if p:
            df = read_zip_csv(p, 3)
            if df is not None:
                parts.append(df)
    if not parts:
        return pd.Series(dtype=float)
    f = pd.concat(parts)
    ts = pd.to_datetime(pd.to_numeric(f.iloc[:, 0], errors="coerce"), unit="ms")
    rate = pd.to_numeric(f.iloc[:, -1], errors="coerce")
    s = pd.Series(rate.values, index=ts).dropna()
    s = s[~s.index.duplicated()].sort_index()
    return s.resample("1D").sum()


def minute_close_after(sym, ts):
    """close of the first 1-minute candle that ends after ts (the candle containing ts)."""
    for day in (ts.normalize(), ts.normalize() + pd.Timedelta(days=1)):
        ds = day.strftime("%Y-%m-%d")
        p = cached(f"{ARCH}/daily/klines/{sym}/1m/{sym}-1m-{ds}.zip", os.path.join(CACHE, "1m", sym, f"{ds}.zip"))
        if not p:
            continue
        df = read_zip_csv(p, 5)
        if df is None:
            continue
        t = pd.to_datetime(pd.to_numeric(df.iloc[:, 0]), unit="ms")
        c = pd.to_numeric(df.iloc[:, 4])
        k = np.searchsorted(t.values, ts.floor("min").to_datetime64())
        if k < len(t):
            return t.iloc[k] + pd.Timedelta(minutes=1), float(c.iloc[k])
    return None


# ============================================================================ announcements
def fetch_announcements(start):
    """Binance CMS article titles + publish times (ms) from the delisting (161) and news (49) catalogs."""
    p = os.path.join(CACHE, "announcements.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    rows = []
    for cat in (161, 49, 48):
        for page in range(1, 400):
            data = http_get(f"{CMS}?type=1&catalogId={cat}&pageNo={page}&pageSize=50")
            if data is None:
                break
            try:
                js = json.loads(data)
                cats = js.get("data", {}).get("catalogs", []) or []
                arts = [a for c in cats for a in (c.get("articles") or [])]
            except (ValueError, AttributeError) as e:
                print(f"  bad CMS page cat {cat} p{page}: {e}"); break
            if not arts:
                break
            rows += [(int(a.get("releaseDate", 0)), a.get("title", "")) for a in arts]
            if min(int(a.get("releaseDate", 0)) for a in arts) < start.value // 10**6:
                break
            time.sleep(0.3)
    if not rows:
        raise RuntimeError("could not read Binance announcements (binance.com unreachable?). "
                           "Pass --announcements FILE with columns ts_ms,title.")
    df = pd.DataFrame(rows, columns=["ts_ms", "title"]).drop_duplicates().sort_values("ts_ms")
    df.to_csv(p, index=False)
    return df


def parse_tokens(fragment):
    fragment = re.sub(r"\(.*?\)", "", fragment)
    toks = re.split(r",|&|\band\b", fragment)
    return [t.strip().upper() for t in toks if re.fullmatch(r"[A-Z0-9]{2,15}", t.strip().upper() or "")]


def monitoring_events(ann):
    ev = []
    for ts, title in zip(ann.ts_ms, ann.title):
        if "Monitoring Tag" not in title or "Include" not in title:
            continue
        m = re.search(r"to Include (.+?)(?:,? and Remove|, Remove| on 20\d\d|$)", title)
        if m:
            for tok in parse_tokens(m.group(1)):
                ev.append((pd.Timestamp(int(ts), unit="ms"), tok, title))
    return pd.DataFrame(ev, columns=["ts", "token", "title"])


def delist_notices(ann):
    out = []
    for ts, title in zip(ann.ts_ms, ann.title):
        if "Will Delist" not in title and "will delist" not in title.lower():
            continue
        frag = re.sub(r"(?i).*will delist", "", title)
        frag = re.sub(r"(?i)\bon 20\d\d.*", "", frag)
        frag = re.sub(r"(?i)usd.?-m|perpetual contracts?|perpetual|contracts?|futures|margin|spot|trading pairs?", " ", frag)
        for tok in parse_tokens(frag):
            out.append((pd.Timestamp(int(ts), unit="ms"), re.sub(r"(USDT|1000)", "", tok)))
    return pd.DataFrame(out, columns=["ts", "token"])


# ============================================================================ indicators
def atr_pct(d, n=14):
    h, l, c = d.high, d.low, d.close
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return (tr.ewm(alpha=1 / n, adjust=False).mean() / c)


def beta(coin_d, btc_d, t):
    a = coin_d.close.pct_change().loc[:t].iloc[-91:-1]
    b = btc_d.close.pct_change().reindex(a.index)
    m = a.notna() & b.notna()
    if m.sum() < 90 or b[m].var() <= 0:
        return 1.0
    return float(np.cov(a[m], b[m])[0, 1] / b[m].var())


def supertrend(h, l, c, n, mult):
    T = len(c); pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
    hl2 = (h + l) / 2; ub, lb = hl2 + mult * atr, hl2 - mult * atr
    fu, fl, d = np.full(T, np.nan), np.full(T, np.nan), np.zeros(T)
    for i in range(T):
        if not np.isfinite(atr[i]):
            continue
        if i == 0 or not np.isfinite(fu[i - 1]):
            fu[i], fl[i], d[i] = ub[i], lb[i], 1
            continue
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        d[i] = 1 if c[i] > fu[i - 1] else (-1 if c[i] < fl[i - 1] else d[i - 1])
    return d, fu, fl, atr


def chop(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    s = pd.Series(tr).rolling(n).sum().to_numpy()
    rng = pd.Series(h).rolling(n).max().to_numpy() - pd.Series(l).rolling(n).min().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * np.log10(s / rng) / np.log10(n)


# ============================================================================ event engine
def run_events(events, D, F, btc, btcF, a, b, use_stop, max_open=MAX_OPEN):
    """events: DataFrame(kind, coin, sym, entry_ts, entry_px or nan, exit_rule...). Returns per-event rows
    and a daily equity P&L series (hedged and raw)."""
    days = pd.date_range(a.normalize(), b.normalize(), freq="1D")
    pnl_h = pd.Series(0.0, index=days); pnl_r = pd.Series(0.0, index=days)
    rows, open_until = [], []
    busy = {}
    for ev in events.sort_values("entry_ts").itertuples():
        d = D.get(ev.sym)
        if d is None:
            continue
        t0 = ev.entry_ts
        open_until = [x for x in open_until if x > t0]
        if len(open_until) >= max_open or busy.get(ev.coin, pd.Timestamp.min) > t0:
            continue
        day0 = t0.normalize()
        if day0 not in d.index or day0 < a or day0 > b:
            continue
        a14 = atr_pct(d).loc[:day0]
        # ATR(14) needs 15 days; new listings (C) enter on day 3, so there the ATR is the Wilder average
        # of the true ranges available (>= 3 days). A and B coins always have >= 15 days.
        if len(a14) < (4 if ev.kind == "C" else 15) or not np.isfinite(a14.iloc[-1]):
            continue
        atrp = float(a14.iloc[-1])
        e = ev.entry_px if np.isfinite(ev.entry_px) else float(d.close.loc[day0])
        risk = 0.005 if ev.kind in ("A", "B") else 0.0025
        N = risk / (2 * atrp)                              # notional as a fraction of equity
        bt = beta(d, btc, day0)
        hN = bt * N
        horizon = ev.exit_ts
        path = d.close.loc[day0:horizon]
        if len(path) < 2:
            continue
        stop = e * (1 + 2 * atrp)
        fpay = 0.0; exit_day = path.index[-1]; exit_px = float(path.iloc[-1]); why = "time"
        fcoin = F.get(ev.sym, pd.Series(dtype=float))
        for dd, px in path.iloc[1:].items():
            fpay += -float(fcoin.get(dd, 0.0))               # short pays when funding < 0
            if ev.kind == "C" and fpay > 0.03:
                exit_day, exit_px, why = dd, float(px), "funding"; break
            if (ev.kind == "A" or use_stop) and px >= stop:
                exit_day, exit_px, why = dd, float(px), "stop"; break
            if dd >= horizon:
                exit_day, exit_px, why = dd, float(px), "time"; break
        # daily marked-to-market P&L (fraction of equity)
        cp = d.close.loc[day0:exit_day].copy(); cp.iloc[0] = e
        coin_ret = -(cp.pct_change().fillna(0.0)) * N
        cf_ = pd.Series([float(fcoin.get(x, 0.0)) for x in cp.index], index=cp.index) * N
        cf_.iloc[0] = 0.0
        bp = btc.close.reindex(cp.index).ffill()
        hedge_ret = bp.pct_change().fillna(0.0) * hN
        hf = -pd.Series([float(btcF.get(x, 0.0)) for x in cp.index], index=cp.index) * hN
        hf.iloc[0] = 0.0
        fees_r = 2 * FEE * N; fees_h = fees_r + 2 * FEE * hN
        raw = coin_ret + cf_; hed = raw + hedge_ret + hf
        raw.iloc[0] -= FEE * N; raw.iloc[-1] -= FEE * N
        hed.iloc[0] -= FEE * (N + hN); hed.iloc[-1] -= FEE * (N + hN)
        pnl_r = pnl_r.add(raw.reindex(days).fillna(0.0), fill_value=0.0)
        pnl_h = pnl_h.add(hed.reindex(days).fillna(0.0), fill_value=0.0)
        rows.append(dict(kind=ev.kind, coin=ev.coin, entry=day0, exit=exit_day, why=why, notional=N, beta=bt,
                         raw=float(raw.sum()), hedged=float(hed.sum()), raw_pct=float(raw.sum() / N), hedged_pct=float(hed.sum() / N)))
        open_until.append(exit_day); busy[ev.coin] = exit_day
    return pd.DataFrame(rows), pnl_r, pnl_h


# ============================================================================ Supertrend book (benchmark)
def book_pnl(B4, a, b):
    """daily equity P&L of Dante's Supertrend book, 1% risk per trade, marked to market at 4h closes."""
    out = []
    for sym, d in B4.items():
        o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        tr, fu, fl, A = supertrend(h, l, c, 10, 3.0)
        tr2, fu2, fl2, _ = supertrend(h, l, c, 10, 2.0)
        dly = d.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
        dtr, _, _, _ = supertrend(dly.high.to_numpy(float), dly.low.to_numpy(float), dly.close.to_numpy(float), 10, 3.0)
        dser = pd.Series(np.where(dtr == 0, np.nan, dtr), index=dly.index + pd.Timedelta("1D"))
        daily = dser.reindex(dser.index.union(d.index + pd.Timedelta("4h"))).ffill().reindex(d.index + pd.Timedelta("4h")).to_numpy()
        vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy(); ch = chop(h, l, c, 14)
        cumR = np.zeros(len(c)); i = 25
        while i < len(c) - 2:
            if not (tr[i] != tr[i - 1] and tr[i] != 0 and tr[i - 1] != 0 and d.index[i] >= a and d.index[i] <= b):
                i += 1; continue
            side = int(tr[i])
            if not (np.isfinite(daily[i]) and daily[i] == side and np.isfinite(vavg[i]) and v[i] > 1.5 * vavg[i]
                    and np.isfinite(ch[i]) and ch[i] < 55):
                i += 1; continue
            line = fl[i] if side > 0 else fu[i]
            if not (np.isfinite(line) and np.isfinite(A[i])):
                i += 1; continue
            stop = line - side * 0.25 * A[i]; e = o[i + 1]; risk = (e - stop) * side
            if not (risk > 0):
                i += 1; continue
            tp1 = e + side * 1.5 * risk; size = 1.0; real = -FEE * e / risk; got = False; ex_next = False
            j = i + 1
            while j < len(c):
                if ex_next:
                    real += size * side * (o[j] - e) / risk - FEE * e / risk; size = 0.0; break
                if (l[j] <= stop) if side > 0 else (h[j] >= stop):
                    px = min(stop, o[j]) if side > 0 else max(stop, o[j])
                    real += size * side * (px - e) / risk - FEE * e / risk; size = 0.0; break
                if not got and ((h[j] >= tp1) if side > 0 else (l[j] <= tp1)):
                    real += 0.5 * side * (tp1 - e) / risk - 0.5 * FEE * e / risk; size = 0.5; got = True
                    stop = max(stop, e) if side > 0 else min(stop, e)
                ln = fl[j] if side > 0 else fu[j]
                if np.isfinite(ln) and tr[j] == side:
                    stop = max(stop, ln - 0.25 * A[j]) if side > 0 else min(stop, ln + 0.25 * A[j])
                cumR[j] += real + size * side * (c[j] - e) / risk
                if tr[j] == -side or (got and tr2[j] == -side and tr2[j - 1] == side):
                    ex_next = True
                j += 1
            # convert this trade's cumulative R path into per-bar increments
            seg = np.zeros(len(c)); last = 0.0
            for k in range(i + 1, min(j + 1, len(c))):
                now = cumR[k] if k < j else real
                seg[k] = now - last; last = now
            cumR[i + 1:min(j + 1, len(c))] = 0.0
            out.append(pd.Series(seg * 0.01, index=d.index + pd.Timedelta("4h")))
            i = j + 1
    if not out:
        return pd.Series(dtype=float)
    s = pd.concat(out, axis=1).sum(axis=1)
    return s.resample("1D").sum().reindex(pd.date_range(a.normalize(), b.normalize(), freq="1D")).fillna(0.0)


# ============================================================================ reporting
def weekly(s):
    return s.resample("W").sum()


def stats(s):
    w = weekly(s)
    sh = w.mean() / w.std() * math.sqrt(52) if w.std() > 0 else 0.0
    eq = 1 + s.cumsum()
    dd = float((eq - eq.cummax()).min())
    return sh, dd, float((w < 0).mean())


def pf(x):
    g, l = x[x > 0].sum(), -x[x < 0].sum()
    return g / l if l > 0 else float("inf")


def report(name, ev, pr, ph, btc_w, book_w):
    if ev is None or len(ev) == 0:
        print(f"\n--- {name}: no events ---"); return None
    print(f"\n--- {name}: {len(ev)} events ---")
    for lab, col, s in (("hedged", "hedged", ph), ("raw", "raw", pr)):
        sh, dd, lw = stats(s)
        print(f"  {lab:<6} win {(ev[col]>0).mean()*100:3.0f}%  avg {ev[col+'_pct'].mean()*100:+.2f}% of notional per event"
              f"  PF {pf(ev[col]):.2f}  weekly Sharpe {sh:+.2f}  max DD {dd*100:.2f}% of equity  losing weeks {lw*100:.0f}%")
    yrs = ev.groupby(ev.entry.dt.year).hedged.agg(["count", "sum"])
    print("  hedged by year (events, % of equity):", {int(k): (int(v["count"]), round(100 * float(v["sum"]), 2)) for k, v in yrs.iterrows()})
    w = weekly(ph)
    print(f"  weekly corr: BTC {w.corr(btc_w):+.2f}   Supertrend book {w.corr(book_w):+.2f}")
    print(f"  exits: {ev.why.value_counts().to_dict()}")
    return dict(pf=pf(ev.hedged), n=len(ev), yrs_pos=int((yrs["sum"] > 0).sum()), nyrs=len(yrs), corr=float(w.corr(book_w)))


# ============================================================================ main
def build_events(kind_set, syms, D, ann, unlocks, a, b):
    ev = []
    base = {s[:-4] if not s.startswith("1000") else s[4:-4]: s for s in syms}
    if "C" in kind_set:
        for s, d in D.items():
            if s == "BTCUSDT" or d is None or len(d) < 5:
                continue
            first = d.index[0]
            if first < pd.Timestamp("2019-12-01"):
                continue
            t = d.index[3] if len(d) > 3 else None                # close of day 3 after the first trading day
            if t is None or t < a or t > b:
                continue
            ev.append(dict(kind="C", coin=base_of(s), sym=s, entry_ts=t, entry_px=np.nan, exit_ts=t + pd.Timedelta(days=90)))
    if "B" in kind_set and ann is not None:
        mon = monitoring_events(ann); dl = delist_notices(ann)
        for r in mon.itertuples():
            s = base.get(r.token)
            if s is None or r.ts < a or r.ts > b:
                continue
            d = D.get(s)
            if d is None or r.ts.normalize() not in d.index:
                continue                                          # perp must exist and trade then
            got = minute_close_after(s, r.ts)
            if got is None:
                continue
            t1, px = got
            exit_ts = r.ts.normalize() + pd.Timedelta(days=30)
            later = dl[(dl.token == r.token) & (dl.ts > r.ts)]
            if len(later):
                exit_ts = min(exit_ts, later.ts.iloc[0].normalize() + pd.Timedelta(days=1))
            ev.append(dict(kind="B", coin=r.token, sym=s, entry_ts=t1, entry_px=px, exit_ts=exit_ts))
    if "A" in kind_set and unlocks is not None:
        for r in unlocks.itertuples():
            cat = str(r.category).lower()
            if not (("team" in cat or "investor" in cat) and float(r.pct_circulating) >= 5.0):
                continue
            s = base.get(str(r.symbol).upper())
            if s is None:
                continue
            u = pd.Timestamp(r.unlock_date).normalize(); t = u - pd.Timedelta(days=30)
            if pd.isna(pd.Timestamp(r.public_date)) or pd.Timestamp(r.public_date) > t or t < a or t > b:
                continue
            ev.append(dict(kind="A", coin=str(r.symbol).upper(), sym=s, entry_ts=t, entry_px=np.nan, exit_ts=u + pd.Timedelta(days=14)))
    return pd.DataFrame(ev)


def base_of(sym):
    s = sym[:-4]
    return s[4:] if s.startswith("1000") else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unlocks"); ap.add_argument("--announcements")
    ap.add_argument("--sanity", action="store_true"); ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    a, b = (pd.Timestamp("2021-01-01"), pd.Timestamp("2022-12-31")) if args.sanity else (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-11-30"))
    pre = a - pd.Timedelta(days=200); post = b + pd.Timedelta(days=95)
    print(f"Period {a.date()} -> {b.date()}  (cache {CACHE})", flush=True)
    syms = list_symbols()
    print(f"{len(syms)} USDT-M perpetual symbols in the archive (delisted included)", flush=True)
    D = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for s, d in zip(syms, ex.map(lambda s: daily_klines(s, pre, post), syms)):
            if d is not None and len(d):
                D[s] = d
    print(f"daily candles for {len(D)} symbols", flush=True)
    btc = D["BTCUSDT"]; btcF = funding("BTCUSDT", pre, post)
    ann = None
    if args.announcements:
        ann = pd.read_csv(args.announcements)
    else:
        try:
            ann = fetch_announcements(pre)
        except RuntimeError as e:
            print(f"  B skipped: {e}")
    unl = pd.read_csv(args.unlocks) if args.unlocks else None
    kinds = {"B", "C"} | ({"A"} if unl is not None else set())
    E = build_events(kinds, syms, D, ann, unl, a, b)
    if len(E) == 0:
        print("no events built"); return
    print("events:", E.kind.value_counts().to_dict(), flush=True)
    F = {}
    for s in sorted(set(E.sym)):
        F[s] = funding(s, pre, post)
    print("building the Supertrend book benchmark (4h)...", flush=True)
    B4 = {}
    for c in BOOK_COINS:
        d4 = bars_4h(f"{c}USDT", a - pd.Timedelta(days=60), b)
        if d4 is not None and len(d4) > 500:
            B4[c] = d4
    book = book_pnl(B4, a, b)
    btc_w = weekly(btc.close.pct_change().reindex(book.index).fillna(0.0)); book_w = weekly(book)
    sh, dd, lw = stats(book)
    print(f"\nSupertrend book alone ({len(B4)} coins, 1% risk): weekly Sharpe {sh:+.2f}, max DD {dd*100:.1f}%, losing weeks {lw*100:.0f}%")
    res = {}
    for use_stop in (False, True):
        tag = " + ATR stop (robustness)" if use_stop else ""
        print(f"\n================ {'ROBUSTNESS: ATR stop on B and C' if use_stop else 'MAIN TEST'} ================")
        allr, allh, alle = [], [], []
        for k in sorted(kinds):
            ev, pr, ph = run_events(E[E.kind == k], D, F, btc, btcF, a, b, use_stop)
            r = report(f"{k}{tag}", ev, pr, ph, btc_w, book_w)
            if not use_stop:
                res[k] = r
        ev, pr, ph = run_events(E, D, F, btc, btcF, a, b, use_stop)
        r = report(f"COMBINED SLEEVE{tag}", ev, pr, ph, btc_w, book_w)
        if not use_stop:
            res["ALL"] = r
            comb = book.add(ph, fill_value=0.0)
            s2, d2, l2 = stats(comb)
            print(f"\n  Supertrend book alone:   Sharpe {sh:+.2f}  max DD {dd*100:.1f}%  losing weeks {lw*100:.0f}%")
            print(f"  book + sleeve (hedged):  Sharpe {s2:+.2f}  max DD {d2*100:.1f}%  losing weeks {l2*100:.0f}%")
            if not args.sanity:
                print("\n================ PASS BAR (2023-26) ================")
                for k in sorted(kinds):
                    x = res.get(k)
                    if x is None:
                        print(f"  {k}: no events -> FAIL"); continue
                    ok = x["pf"] >= 1.3 and x["n"] >= 30 and x["yrs_pos"] >= 3 and x["corr"] <= 0.3
                    print(f"  {k}: PF {x['pf']:.2f} (>=1.3), events {x['n']} (>=30), years up {x['yrs_pos']}/{x['nyrs']} (>=3),"
                          f" corr {x['corr']:+.2f} (<=0.3) -> {'PASS' if ok else 'FAIL'}")
                better = s2 > sh or (d2 > dd and s2 >= sh)
                print(f"  sleeve improves the book: {'YES' if better else 'NO'}")


def selftest():
    """offline: synthetic coins, synthetic listings and announcements; checks the engine runs and a
    zero-edge world shows no edge."""
    print("selftest (synthetic, zero edge expected)")
    g = np.random.default_rng(1)
    idx = pd.date_range("2022-06-01", "2026-11-30", freq="1D")
    def walk(n, vol, start=100):
        # martingale: E[next price] = this price (log drift -vol^2/2), so shorts and longs both have zero edge
        return start * np.exp(np.cumsum(g.normal(-0.5 * vol * vol, vol, n)))
    D = {}
    btc = pd.DataFrame({"close": walk(len(idx), 0.03)}, index=idx)
    for k in ("open", "high", "low"):
        btc[k] = btc.close
    btc["high"] *= 1.01; btc["low"] *= 0.99; btc["volume"] = 1.0
    D["BTCUSDT"] = btc
    ev = []
    for i in range(300):
        st = idx[g.integers(200, len(idx) - 200)]
        n = int((idx[-1] - st).days) + 1
        c = walk(n, 0.06)
        d = pd.DataFrame({"close": c}, index=pd.date_range(st, periods=n, freq="1D"))
        d["open"] = d.close.shift().fillna(d.close); d["high"] = d[["open", "close"]].max(axis=1) * 1.02
        d["low"] = d[["open", "close"]].min(axis=1) * 0.98; d["volume"] = 1.0
        s = f"T{i}USDT"; D[s] = d
        t = d.index[3]
        ev.append(dict(kind="C", coin=f"T{i}", sym=s, entry_ts=t, entry_px=np.nan, exit_ts=t + pd.Timedelta(days=90)))
    E = pd.DataFrame(ev)
    a, b = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-11-30")
    E = E[(E.entry_ts >= a) & (E.entry_ts <= b)]
    F = {s: pd.Series(0.0001, index=D[s].index) for s in E.sym}
    btcF = pd.Series(0.0001, index=idx)
    r, pr, ph = run_events(E, D, F, btc, btcF, a, b, use_stop=False)
    bw = weekly(btc.close.pct_change().reindex(pd.date_range(a, b)).fillna(0.0))
    report("synthetic C", r, pr, ph, bw, bw)
    assert len(r) > 10, "engine produced too few events"
    se = r.hedged_pct.std() / math.sqrt(len(r))
    print(f"  mean hedged {r.hedged_pct.mean()*100:+.2f}% per event, standard error {se*100:.2f}%")
    assert abs(r.hedged_pct.mean()) < 3 * se + 0.01, "zero-edge world shows an edge: check the engine"
    print("\nselftest OK")


if __name__ == "__main__":
    main()
