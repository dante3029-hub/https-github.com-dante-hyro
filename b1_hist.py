#!/usr/bin/env python3
"""b1_hist.py -- PRE-REGISTERED (17 Dec 2026, committed before the 2019-23 run): the picture's momentum-swing BREAKOUT
(B1 in picture_tests.py, daily, long only) on Binance USDT-M 2019-23, never seen, dead coins included.
On 2023-26 it made +0.529R a trade vs +0.038R for random twins, halves +0.749 / +0.357, t 1.98 (bar 2.3): close.
RULES  exactly picture_tests.run_B(kind="B1") on daily candles (copied by import, nothing changed).
VERDICT  PASS if avg R after fees > 0, beats random twins with monthly t > 2.0, and both halves (split at the middle
         trade) are positive.
USAGE  python3 b1_hist.py            server: downloads daily klines (cached in ./binance_cache, shared with s1_hist.py)
       python3 b1_hist.py --local    taker_data 2023-26: must reproduce picture_tests.py's B1 1D line
       python3 b1_hist.py --selftest random-walk prices: must REJECT
Needs picture_tests.py and s1_hist.py in the same folder."""
import io, math, os, sys, zipfile
import numpy as np, pandas as pd
import s1_hist as H
import picture_tests as P


def load_hist():
    os.makedirs(H.CACHE, exist_ok=True); out = {}
    for n, s in enumerate(H.SYMBOLS):
        sym, parts = f"{s}USDT", []
        for ym in H.months():
            p = os.path.join(H.CACHE, f"{sym}-1d-{ym}.zip")
            if not H.fetch(f"{H.BASE}/{sym}/1d/{sym}-1d-{ym}.zip", p):
                continue
            try:
                with zipfile.ZipFile(p) as z:
                    df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
                if not str(df.iloc[0, 0]).replace(".", "").isdigit():
                    df = df.iloc[1:]
                df = df.iloc[:, :6]; df.columns = ["t", "open", "high", "low", "close", "volume"]; parts.append(df)
            except Exception as e:
                print(f"  bad file {p}: {e}", flush=True)
        if parts:
            d = pd.concat(parts).astype(float)
            d.index = pd.DatetimeIndex(pd.to_datetime(d.t.astype("int64"), unit="ms")).normalize()
            d = d[~d.index.duplicated()].sort_index()[["open", "high", "low", "close", "volume"]]
            d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1) & (d.high >= d.low)]
            if len(d) > 120:
                out[s] = d
        print(f"  {n+1}/{len(H.SYMBOLS)} {s}", flush=True)
    return out


def selftest():
    rg = np.random.default_rng(5); days = pd.date_range("2019-09-01", "2023-08-31"); out = {}
    for j in range(50):
        c = 10 * np.exp(np.cumsum(rg.normal(0, 0.045, len(days)))); w = np.abs(rg.normal(0, 0.03, len(days))) * c
        o = np.r_[c[0], c[:-1]]
        out[f"R{j}"] = pd.DataFrame({"open": o, "high": np.maximum(o, c) + w, "low": np.minimum(o, c) - w, "close": c,
                                     "volume": rg.lognormal(10, 0.5, len(days))}, index=days)
    return out


if __name__ == "__main__":
    mode = "local" if "--local" in sys.argv else "selftest" if "--selftest" in sys.argv else "hist"
    if mode == "local":
        data, tf = P.load(), "1D"
    else:
        data, tf = (selftest() if mode == "selftest" else load_hist()), "1h"     # "1h" = use the daily candles as given
    print(f"\n== B1 momentum-swing breakout, daily, {mode}: {len(data)} coins ==")
    df = P.run_B(data, tf, "B1").dropna().sort_values("ts")
    if mode == "local":
        P.report("B1 breakout 1D (local)", df, "R")
    else:
        ex = df.r - df.twin; m = ex.groupby(df.ts.dt.to_period("M")).mean()
        t = m.mean() / (m.std() / math.sqrt(len(m))) if len(m) > 2 else 0.0
        half = len(df) // 2; h1, h2 = df.r.iloc[:half].mean(), df.r.iloc[half:].mean()
        ok = df.r.mean() > 0 and t > 2.0 and h1 > 0 and h2 > 0
        yrs = "  ".join(f"{y} {g.r.mean():+.2f}R ({len(g)})" for y, g in df.groupby(df.ts.dt.year))
        print(f"  {len(df)} trades  win {100*(df.r>0).mean():.0f}%  avg {df.r.mean():+.3f}R  random twins {df.twin.mean():+.3f}R  "
              f"t {t:+.2f}  halves {h1:+.3f} / {h2:+.3f}\n  by year: {yrs}\n  PRE-REGISTERED VERDICT: {'PASS' if ok else 'REJECT'}")
