#!/usr/bin/env python3
"""
s1_hist.py -- S1 RESIDUAL MOMENTUM (beta-neutral) on Binance 2019-23, NEVER SEEN (pre-registered 14 Dec 2026).
Passed the side_hunt.py battery on 2023-26 (Sharpe 1.46, halves 1.46 / 1.45, t 2.65, raised book Sharpe in both
halves). Rules are copied from side_hunt.py, unchanged:
  M = equal-weight daily return of coins trading (>= 10); beta = rolling 60-day beta to M (min 40 days);
  residual e = r - beta(t-1) * M; score = 21-day sum of e (min 15); long top 6, short bottom 6 (>= 12 coins);
  each day's picks held 7 days (7 staggered slices, 0.5/6 per name); whole position beta-hedged daily with the
  equal-weight market basket; decided at the close, held from the next day; fees 0.085% per side.
  Funding is NOT charged on 2019-23 (no funding history in this download); on 2023-26 it cost little (see --local).
CONTROL  each day the same number of longs and shorts drawn at random from coins with a score (20 draws), same
  slices, sizing and hedge. Excess = S1 - control average.
PRE-REGISTERED VERDICT (2019-23):  PASS if NET monthly t > 2.0 AND excess monthly t > 2.0, Sharpe > 0 in both
  halves, and average > 0. (Net t added before any 2019-23 result: the random-pick control re-draws coins every
  day and pays far more fees than S1, which flatters the excess, so the net t is the stricter test.)
INFO (not part of the verdict): correlation with plain momentum and with the trend leg (10/40 + Supertrend+structure
  + Turtle), and Sharpe of trend+momentum with S1 added / S1 replacing momentum.
USAGE  python3 s1_hist.py            (server: Binance 2019-23 daily, cached in ~/binance_hist_1d)
       python3 s1_hist.py --local    (2023-26 taker_data, must reproduce side_hunt.py's S1 exactly)
       python3 s1_hist.py --selftest (random-walk prices: should show no edge)
"""
import io
import math
import os
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from datetime import date

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
FEE = 0.00085
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
CACHE = os.path.expanduser("~/binance_hist_1d")
H_START, H_END = date(2019, 9, 1), date(2023, 1, 31)
SYMBOLS = """BTC ETH BNB XRP ADA DOGE SOL DOT AVAX MATIC LINK LTC BCH TRX ETC XLM ATOM
FIL UNI AAVE SUSHI EOS XTZ THETA VET ALGO NEAR FTM SAND MANA AXS LUNA FTT SRM CHZ ENJ
ZEC DASH XMR COMP SNX 1INCH CRV GRT ICP EGLD KSM WAVES ONE ZIL NEO IOTA QTUM ONT BAT
OMG RUNE KAVA ALPHA""".split()


# ------------------------------------------------------------------ data
def fetch(url, dest, tries=4):
    if os.path.exists(dest) or os.path.exists(dest + ".404"):
        return os.path.exists(dest)
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            with open(dest + ".part", "wb") as f:
                f.write(data)
            os.replace(dest + ".part", dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                open(dest + ".404", "w").close()
                return False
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
        if m == 13:
            y, m = y + 1, 1


def load_hist():
    os.makedirs(CACHE, exist_ok=True)
    out = {}
    for n, s in enumerate(SYMBOLS):
        sym, parts = f"{s}USDT", []
        for ym in months():
            p = os.path.join(CACHE, f"{sym}-1d-{ym}.zip")
            if not fetch(f"{BASE}/{sym}/1d/{sym}-1d-{ym}.zip", p):
                continue
            try:
                with zipfile.ZipFile(p) as z:
                    raw = z.read(z.namelist()[0])
                df = pd.read_csv(io.BytesIO(raw), header=None)
                if not str(df.iloc[0, 0]).replace(".", "").isdigit():
                    df = df.iloc[1:]
                df = df.iloc[:, :5]
                df.columns = ["t", "open", "high", "low", "close"]
                parts.append(df)
            except Exception as e:                         # a corrupt month must not stop the run
                print(f"  bad file {p}: {e}", flush=True)
        if parts:
            d = pd.concat(parts).astype(float)
            d.index = pd.DatetimeIndex(pd.to_datetime(d.t.astype("int64"), unit="ms")).normalize()
            out[s] = d[["high", "low", "close"]]
        print(f"  {n+1}/{len(SYMBOLS)} {s}", flush=True)
    return out


def load_local():
    out = {}
    for f in sorted(os.listdir("taker_data")):
        if not f.endswith("_1h.csv"):
            continue
        d = pd.read_csv("taker_data/" + f, usecols=["open_time", "open", "high", "low", "close"])
        d.index = pd.to_datetime(d.open_time, unit="ms")
        d = d[~d.index.duplicated()].sort_index()
        g = d.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        out[f[:-7]] = g[(g.high > g.low) & (g > 0).all(axis=1)][["high", "low", "close"]]
    return out


def selftest_data():
    idx = pd.date_range("2019-09-01", "2023-01-31", freq="1D")
    out = {}
    for i in range(40):
        g = np.random.default_rng(i)
        mkt = np.random.default_rng(999).normal(0, 0.035, len(idx))
        r = 1.2 * mkt + g.normal(0, 0.03, len(idx))
        c = 100 * np.exp(np.cumsum(r))
        out[f"C{i}"] = pd.DataFrame({"high": c * 1.02, "low": c * 0.98, "close": c}, index=idx)
    return out


def frames(data):
    clean = {}
    for k, d in data.items():
        d = d[~d.index.duplicated()].sort_index().dropna()
        d = d[(d > 0).all(axis=1) & (d.high > d.low)]
        if len(d) > 120:
            clean[k] = d
    idx = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in clean.values()])))
    C = pd.DataFrame({k: v.close for k, v in clean.items()}).reindex(idx)
    H = pd.DataFrame({k: v.high for k, v in clean.items()}).reindex(idx)
    L = pd.DataFrame({k: v.low for k, v in clean.items()}).reindex(idx)
    return C, H, L


def load_funding(idx, cols):
    if not os.path.isdir("funding_data"):
        return None
    F = {}
    for f in sorted(os.listdir("funding_data")):
        if f.endswith("_funding.csv") and f.replace("_funding.csv", "") in cols:
            d = pd.read_csv("funding_data/" + f)
            s = pd.Series(d.rate.astype(float).values, index=pd.to_datetime(d.ts, unit="ms"))
            F[f.replace("_funding.csv", "")] = s[~s.index.duplicated()].sort_index().resample("1D").sum(min_count=1)
    return pd.DataFrame(F).reindex(idx) if F else None


# ------------------------------------------------------------------ engine (copied from side_hunt.py)
def sh(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * math.sqrt(365) if len(x) > 20 and x.std() > 0 else float("nan")


def tmon(x):
    m = pd.Series(x).resample("ME").sum()
    return m.mean() / m.std(ddof=1) * math.sqrt(len(m)) if len(m) > 2 and m.std() > 0 else float("nan")


def top_bottom(score, k=6, minn=12):
    rk = score.rank(axis=1, ascending=False, method="first")
    n = score.notna().sum(axis=1)
    ok = (n >= minn).values[:, None]
    return rk.le(k) & ok, rk.gt(n.values[:, None] - k) & score.notna() & ok


def slices(daily, hold=7):
    return daily.fillna(0.0).rolling(hold, min_periods=1).sum() / hold


def pnl(w, R, Fd=None):
    w = w.fillna(0.0)
    wl = w.shift(1).fillna(0.0)
    g = (wl * R.reindex_like(w).fillna(0.0)).sum(axis=1)
    fee = w.diff().abs().sum(axis=1).fillna(0.0) * FEE
    fee.iloc[0] = w.iloc[0].abs().sum() * FEE
    fc = (wl * Fd.reindex_like(w).fillna(0.0)).sum(axis=1) if Fd is not None else 0.0
    return g - fee - fc


def hedge(w, beta, avail):
    b = beta.reindex_like(w).fillna(1.0)
    B = (w * b).sum(axis=1)
    a = avail.reindex_like(w).fillna(False).astype(float)
    n = a.sum(axis=1).replace(0, np.nan)
    return w + a.mul((-B / n).fillna(0.0), axis=0)


def roll_beta(R, M, n=60, mp=40):
    Mb = pd.DataFrame(np.repeat(M.values[:, None], R.shape[1], 1), index=R.index, columns=R.columns).where(R.notna())
    mr, mm = R.rolling(n, mp).mean(), Mb.rolling(n, mp).mean()
    cov = (R * Mb).rolling(n, mp).mean() - mr * mm
    var = (Mb * Mb).rolling(n, mp).mean() - mm * mm
    return cov / var.replace(0, np.nan), Mb


def from_active(p, w):
    act = w.abs().sum(axis=1)
    return p[p.index > act[act > 0].index.min()]


# ------------------------------------------------------------------ trend leg (for INFO correlation only)
def supertrend_dir(h, l, c, n=10, m=3.0):
    T = len(c); d = np.full(T, np.nan); pc = np.r_[np.nan, c[:-1]]
    a = np.nan; upp = dnp = np.nan; dirp = 1.0; cnt = 0
    for i in range(T):
        if not (np.isfinite(h[i]) and np.isfinite(l[i]) and np.isfinite(c[i])):
            continue
        tr = h[i] - l[i] if not np.isfinite(pc[i]) else max(h[i] - l[i], abs(h[i] - pc[i]), abs(l[i] - pc[i]))
        cnt += 1; a = tr if not np.isfinite(a) else (a * (n - 1) + tr) / n
        if cnt < n:
            continue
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
    sh_ = sl = np.nan; out = np.full(n, np.nan); s = np.nan
    for t in range(n):
        if np.isfinite(sh_) and c[t] > sh_: s = 1.0
        elif np.isfinite(sl) and c[t] < sl: s = -1.0
        out[t] = s
        if t in pend_h: sh_ = pend_h[t]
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


# ------------------------------------------------------------------ main
def main():
    mode = "selftest" if "--selftest" in sys.argv else "local" if "--local" in sys.argv else "hist"
    data = selftest_data() if mode == "selftest" else load_local() if mode == "local" else load_hist()
    C, H, L = frames(data)
    idx, names = C.index, list(C.columns)
    R = C.pct_change(fill_method=None).clip(-0.9, 3.0)
    avail = C.notna()
    M = R.mean(axis=1).where(R.notna().sum(axis=1) >= 10)
    Fd = load_funding(idx, names) if mode == "local" else None
    beta, Mb = roll_beta(R, M)
    E = R - beta.shift(1) * Mb
    score = E.rolling(21, min_periods=15).sum()
    top, bot = top_bottom(score)
    w = hedge(slices(top.astype(float) - bot.astype(float)) * (0.5 / 6), beta, avail)
    p = from_active(pnl(w, R, Fd), w)
    p_nofund = from_active(pnl(w, R, None), w)

    # random-pick control
    rg = np.random.default_rng(2019)
    nl, ns = top.sum(axis=1).to_numpy(), bot.sum(axis=1).to_numpy()
    okm = score.notna().to_numpy()
    ctrl = []
    for _ in range(20):
        s = np.zeros(C.shape)
        for t in range(len(idx)):
            if nl[t] + ns[t] == 0:
                continue
            cand = np.flatnonzero(okm[t]); rg.shuffle(cand)
            s[t, cand[:nl[t]]] = 1.0; s[t, cand[nl[t]:nl[t] + ns[t]]] = -1.0
        wc = hedge(slices(pd.DataFrame(s, index=idx, columns=names)) * (0.5 / 6), beta, avail)
        ctrl.append(pnl(wc, R, Fd))
    c_avg = pd.concat(ctrl, axis=1).mean(axis=1).reindex(p.index)
    ex = p - c_avg
    mid = p.index[len(p) // 2]
    h1, h2 = sh(p[p.index < mid]), sh(p[p.index >= mid])
    t_ex = tmon(ex)
    label = {"hist": "Binance 2019-23, NEVER SEEN", "local": "2023-26 local (must match side_hunt S1)", "selftest": "random-walk SELFTEST"}[mode]
    print(f"\n== S1 residual momentum, {label}: {len(names)} coins, {p.index[0].date()} -> {p.index[-1].date()} ==")
    print(f"  net Sharpe {sh(p):.2f}  halves {h1:.2f} / {h2:.2f}  (split {mid.date()})  monthly t {tmon(p):+.2f}  "
          f"{p.mean()*36500:+.1f}%/yr at 0.5 gross per side")
    if Fd is not None:
        print(f"  (without funding cash flows: Sharpe {sh(p_nofund):.2f})")
    print(f"  random-pick control Sharpe {sh(c_avg):.2f}; EXCESS Sharpe {sh(ex):.2f}, monthly t {t_ex:+.2f}, "
          f"halves {sh(ex[ex.index<mid]):.2f} / {sh(ex[ex.index>=mid]):.2f}")
    print("  by year: " + "  ".join(f"{y} {sh(g):+.2f} ({g.sum()*100:+.1f}%)" for y, g in p.groupby(p.index.year)))
    m = p.resample("ME").sum()
    print(f"  months up {int((m > 0).sum())}/{len(m)}; corr with market {p.corr(M.reindex(p.index)):.2f}")

    # INFO: plain momentum and trend leg on the same data
    mom = C / C.shift(21) - 1
    mt, mb = top_bottom(mom)
    wm = slices(mt.astype(float) - mb.astype(float)) * (0.5 / 6)
    pm = pnl(wm, R, Fd).reindex(p.index)
    per = lambda f: pd.DataFrame({k: f(H[k].to_numpy(), L[k].to_numpy(), C[k].to_numpy()) for k in names}, index=idx)
    t1040 = np.sign(C.rolling(10).mean() - C.rolling(40).mean())
    st, ms = per(supertrend_dir), per(structure)
    sts = st.where(st == ms, 0.0).where(ms.notna() & st.notna())
    leg = pd.concat([t1040, sts, per(turtle)]).groupby(level=0).mean()
    wt = leg.div(leg.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    ptr = pnl(wt, R, Fd).reindex(p.index)
    J = pd.DataFrame({"trend": ptr, "mom": pm, "s1": p}).dropna(); J = J / J.std()
    print(f"\n  INFO: plain momentum Sharpe {sh(pm):.2f}, trend leg {sh(ptr):.2f}; corr S1-momentum {J.s1.corr(J.mom):.2f}, "
          f"S1-trend {J.s1.corr(J.trend):.2f}")
    for nm, x in [("trend + momentum", J[["trend", "mom"]].mean(axis=1)),
                  ("trend + momentum + S1", J.mean(axis=1)),
                  ("trend + S1 (S1 replaces momentum)", J[["trend", "s1"]].mean(axis=1))]:
        print(f"    {nm:<36} Sharpe {sh(x):.2f}  halves {sh(x[x.index<mid]):.2f} / {sh(x[x.index>=mid]):.2f}")
    ok = tmon(p) > 2.0 and t_ex > 2.0 and h1 > 0 and h2 > 0 and p.mean() > 0
    print(f"\n  PRE-REGISTERED VERDICT ({'2019-23' if mode == 'hist' else mode}): {'PASS' if ok else 'REJECT'}"
          f"  (needs net t > 2.0 and excess t > 2.0, both halves > 0, average > 0)\n")


if __name__ == "__main__":
    main()
