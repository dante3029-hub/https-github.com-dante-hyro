#!/usr/bin/env python3
"""
agree_book.py -- standalone strategy: trade only coins where MOMENTUM and the TREND SYSTEMS agree. (13 Dec 2026)
Self-contained (numpy + pandas). Local: taker_data 2023-26 (where the idea was spotted = in-sample).
Server: --hist downloads Binance USDT-M daily klines Sep 2019 - Jan 2023 (dead coins included) = never seen.

RULES (fixed 13 Dec 2026, before any 2019-23 result)
  momentum  21-day return to the close; rank across all coins with data that day (needs >= 12 coins)
  trend leg average of trend 10/40 (sign of SMA10 - SMA40), Supertrend(10,3) + structure (3-bar swings),
            Turtle S2 (55/20 breakout, 2N stop): a number from -1 to +1 per coin
  LONG      coin is in momentum's top 6 AND trend leg > 0
  SHORT     coin is in momentum's bottom 6 AND trend leg < 0
  holding   each day's picks held 7 days (7 staggered slices), 0.5/6 of a slice per name, decided at the close,
            held from the next day; fees 0.085% per side on turnover; funding not charged
CONTROL   each day, the same NUMBER of longs and shorts picked at random from all coins with data (20 draws),
          same holding and fees. Score = daily excess over the control's average.
VERDICT (pre-registered)
  primary   excess monthly-clustered t > 2.0, excess positive in both halves, and Sharpe > 0
  secondary the LONG picks beat the average coin over the next 7 days, monthly t > 2.0 (the 2023-26 observation)
USAGE  python3 agree_book.py          (local, 2023-26)
       python3 agree_book.py --hist   (server: download Binance 2019-23 daily, then test)
"""
import io, math, os, sys, time, urllib.error, urllib.request, zipfile
from datetime import date
import numpy as np, pandas as pd

FEE = 0.00085
HIST = "--hist" in sys.argv
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
CACHE = os.path.expanduser("~/binance_hist_1d")
H_START, H_END = date(2019, 9, 1), date(2023, 1, 31)
SYMBOLS = """BTC ETH BNB XRP ADA DOGE SOL DOT AVAX MATIC LINK LTC BCH TRX ETC XLM ATOM
FIL UNI AAVE SUSHI EOS XTZ THETA VET ALGO NEAR FTM SAND MANA AXS LUNA FTT SRM CHZ ENJ
ZEC DASH XMR COMP SNX 1INCH CRV GRT ICP EGLD KSM WAVES ONE ZIL NEO IOTA QTUM ONT BAT
OMG RUNE KAVA ALPHA""".split()


def fetch(url, dest, tries=4):
    if os.path.exists(dest) or os.path.exists(dest + ".404"):
        return os.path.exists(dest)
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            with open(dest + ".part", "wb") as f:
                f.write(data)
            os.replace(dest + ".part", dest); return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                open(dest + ".404", "w").close(); return False
            print(f"  HTTP {e.code} {url} (try {k+1})", flush=True)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"  network error {url}: {e} (try {k+1})", flush=True)
        time.sleep(2 * (k + 1))
    return False


def months():
    y, m = H_START.year, H_START.month
    while (y, m) <= (H_END.year, H_END.month):
        yield f"{y}-{m:02d}"
        m += 1
        if m == 13: y, m = y + 1, 1


def load():
    out = {}
    if HIST:
        os.makedirs(CACHE, exist_ok=True)
        for n, s in enumerate(SYMBOLS):
            sym, parts = f"{s}USDT", []
            for ym in months():
                p = os.path.join(CACHE, f"{sym}-1d-{ym}.zip")
                if not fetch(f"{BASE}/{sym}/1d/{sym}-1d-{ym}.zip", p): continue
                try:
                    with zipfile.ZipFile(p) as z:
                        raw = z.read(z.namelist()[0])
                    df = pd.read_csv(io.BytesIO(raw), header=None)
                    if not str(df.iloc[0, 0]).replace(".", "").isdigit(): df = df.iloc[1:]
                    df = df.iloc[:, :5]; df.columns = ["t", "open", "high", "low", "close"]; parts.append(df)
                except Exception as e:
                    print(f"  bad file {p}: {e}", flush=True)
            if parts:
                d = pd.concat(parts).astype(float)
                d.index = pd.DatetimeIndex(pd.to_datetime(d.t.astype("int64"), unit="ms")).normalize()
                out[s] = d[["high", "low", "close"]]
            print(f"  {n+1}/{len(SYMBOLS)} {s}", flush=True)
    else:
        for f in sorted(os.listdir("taker_data")):
            if not f.endswith("_1h.csv"): continue
            d = pd.read_csv("taker_data/" + f, usecols=["open_time", "high", "low", "close"])
            d.index = pd.to_datetime(d.open_time, unit="ms")
            out[f[:-7]] = d[~d.index.duplicated()].sort_index().resample("1D").agg(
                {"high": "max", "low": "min", "close": "last"})
    clean = {}
    for k, d in out.items():
        d = d[~d.index.duplicated()].sort_index().dropna()
        d = d[(d > 0).all(axis=1)]
        d = d[(d.high - d.low) > 0]                     # drop frozen / dead days
        if len(d) > 120: clean[k] = d
    return clean


def supertrend_dir(h, l, c, n=10, m=3.0):
    T = len(c); d = np.full(T, np.nan); pc = np.r_[np.nan, c[:-1]]
    a = np.nan; upp = dnp = np.nan; dirp = 1.0; cnt = 0
    for i in range(T):
        if not (np.isfinite(h[i]) and np.isfinite(l[i]) and np.isfinite(c[i])): continue
        tr = h[i] - l[i] if not np.isfinite(pc[i]) else max(h[i] - l[i], abs(h[i] - pc[i]), abs(l[i] - pc[i]))
        cnt += 1; a = tr if not np.isfinite(a) else (a * (n - 1) + tr) / n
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
        wh, wl = h[i - k:i + k + 1], l[i - k:i + k + 1]
        if np.isfinite(wh).all() and h[i] == wh.max(): pend_h.setdefault(i + k, h[i])
        if np.isfinite(wl).all() and l[i] == wl.min(): pend_l.setdefault(i + k, l[i])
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


def main():
    data = load()
    idx = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in data.values()])))
    names = list(data)
    H = pd.DataFrame({k: data[k].high for k in names}).reindex(idx)
    L = pd.DataFrame({k: data[k].low for k in names}).reindex(idx)
    C = pd.DataFrame({k: data[k].close for k in names}).reindex(idx)
    R = C.pct_change(fill_method=None).clip(-0.9, 3.0)
    t1040 = np.sign(C.rolling(10).mean() - C.rolling(40).mean())
    per = lambda f: pd.DataFrame({k: f(H[k].to_numpy(), L[k].to_numpy(), C[k].to_numpy()) for k in names}, index=idx)
    st, ms, tu = per(supertrend_dir), per(structure), per(turtle)
    sts = st.where(st == ms, 0.0).where(ms.notna() & st.notna())
    leg = pd.concat([t1040, sts, tu]).groupby(level=0).mean()
    mom = C / C.shift(21) - 1
    rk = mom.rank(axis=1, ascending=False); cnt = mom.notna().sum(axis=1)
    ok = (cnt >= 12).values[:, None]
    top = rk.le(6) & ok; bot = rk.gt(cnt.values[:, None] - 6) & mom.notna() & ok
    sig = pd.DataFrame(0.0, index=idx, columns=names)
    sig[top & leg.gt(0)] = 1.0
    sig[bot & leg.lt(0)] = -1.0

    def book(s):
        w = (s.rolling(7, min_periods=1).sum() / 7 * (0.5 / 6)).shift(1)
        return (w * R).sum(axis=1) - w.diff().abs().sum(axis=1) * FEE

    # control: same number of longs / shorts each day, random coins with data
    rg = np.random.default_rng(13)
    nl = sig.gt(0).sum(axis=1).to_numpy(); ns = sig.lt(0).sum(axis=1).to_numpy()
    avail = mom.notna().to_numpy()
    ctrl = []
    for _ in range(20):
        s = np.zeros(sig.shape)
        for t in range(len(idx)):
            if nl[t] + ns[t] == 0: continue
            cand = np.flatnonzero(avail[t]); rg.shuffle(cand)
            s[t, cand[:nl[t]]] = 1.0; s[t, cand[nl[t]:nl[t] + ns[t]]] = -1.0
        ctrl.append(book(pd.DataFrame(s, index=idx, columns=names)))
    real = book(sig); c_avg = pd.concat(ctrl, axis=1).mean(axis=1)
    start = idx[0] + pd.Timedelta(days=70)
    real, c_avg = real[real.index >= start], c_avg[c_avg.index >= start]
    exc = real - c_avg
    mid = real.index[len(real) // 2]
    sh = lambda x: x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0.0
    m = exc.resample("ME").sum(); t = m.mean() / m.std(ddof=1) * math.sqrt(len(m))
    eq = (1 + real).cumprod(); dd = (eq / eq.cummax() - 1).min()
    print(f"\n  {len(names)} coins, {real.index[0].date()} -> {real.index[-1].date()}  "
          f"({'Binance 2019-23, never seen' if HIST else '2023-26, in-sample'})")
    print(f"  picks: {sig.gt(0).sum().sum()} long, {sig.lt(0).sum().sum()} short "
          f"({(sig != 0).sum(axis=1).mean():.1f} new picks a day)")
    print(f"  strategy  Sharpe {sh(real):.2f}  {real.mean()*365*100:+.1f}%/yr  worst DD {dd*100:.1f}%  "
          f"halves {sh(real[real.index<mid]):.2f} / {sh(real[real.index>=mid]):.2f}")
    print(f"  random    Sharpe {sh(c_avg):.2f}")
    h1, h2 = exc[exc.index < mid].mean(), exc[exc.index >= mid].mean()
    print(f"  excess    Sharpe {sh(exc):.2f}  monthly t {t:+.2f}  halves {sh(exc[exc.index<mid]):.2f} / {sh(exc[exc.index>=mid]):.2f}"
          f"  ({int((m>0).sum())}/{len(m)} months up)")
    p1 = t > 2.0 and h1 > 0 and h2 > 0 and sh(real) > 0
    # secondary: long picks vs the average coin over the next 7 days
    fwd = C.shift(-7) / C - 1; rel = fwd.sub(fwd.mean(axis=1), axis=0)
    r = rel[sig.gt(0)].stack().dropna(); r = r[r.index.get_level_values(0) >= start]
    mm = r.groupby(r.index.get_level_values(0).to_period("M")).mean()
    t2 = mm.mean() / mm.std(ddof=1) * math.sqrt(len(mm))
    print(f"  long picks, next 7 days vs average coin: {r.mean()*100:+.2f}%  (n {len(r)}, monthly t {t2:+.2f})")
    print(f"  by year: " + "  ".join(f"{y} {sh(g):+.2f}" for y, g in real.groupby(real.index.year)))
    print(f"\n  VERDICT primary: {'PASS' if p1 else 'REJECT'}   secondary: {'PASS' if t2 > 2.0 else 'REJECT'}\n")


if __name__ == "__main__":
    main()
