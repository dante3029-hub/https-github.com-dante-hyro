#!/usr/bin/env python3
"""
pd_levels.py -- TTrades "only levels you need": PDH, PDL, previous-day EQ, daily open (+ ADR). (12 Dec 2026)
Self-contained (numpy + pandas). Same file runs locally on taker_data (2023-26) and on the server on Binance
2019-23 1h klines (downloaded to ~/binance_hist_1h, dead coins included).

RULES (fixed before any result; UTC days)
  levels   PDH / PDL = previous day's high / low, EQ = (PDH + PDL) / 2, DO = today's 00:00 open,
           ADR = average (high - low) of the last 5 days
  REVERSAL short   first 1h candle today that trades above PDH and CLOSES back below it -> short next open,
                   stop = today's high so far + 0.05 ADR, target = EQ
  REVERSAL long    mirror at PDL, target EQ
  CONTINUATION long   day opened above EQ (DO > EQ); first 1h candle that trades down to EQ and closes back
                      above it -> long next open, stop = that candle's low - 0.05 ADR, target = PDH
  CONTINUATION short  DO < EQ; first candle that trades up to EQ and closes back below it -> short, target PDL
  exits    target or stop on 1h highs/lows (stop first if both in one candle; a gap through the stop fills at the
           open), otherwise close at the end of the UTC day. Minimum stop distance 0.2% (widened if tighter).
           Fees 0.085% per side (taker + slippage). At most one trade per setup type per coin per day.
  ADR variant (secondary, pre-registered): reversals only if today's range so far >= 0.8 ADR (move used up);
           continuations only if today's range so far < 0.8 ADR (room left).
CONTROL   each trade gets 20 random twins: same coin, same side, same stop % and target %, same hour of day,
          random day, same end-of-day exit. Score = excess R over the twins' average.
VERDICT (pre-registered)  combined base strategy passes if the monthly-clustered excess t > 2.0, excess > 0 in
          both halves, and average R after fees > 0. Each setup type on its own needs t > 2.5 (4 types tested).
USAGE  python3 pd_levels.py            (local, taker_data)
       python3 pd_levels.py --hist     (server: download Binance 2019-23 1h, then test)
"""
import io, os, sys, time, urllib.error, urllib.request, zipfile
from datetime import date
import numpy as np, pandas as pd

FEE = 0.00085
MIN_STOP = 0.002
HIST = "--hist" in sys.argv
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
CACHE = os.path.expanduser("~/binance_hist_1h")
H_START, H_END = date(2019, 9, 1), date(2023, 1, 31)
SPLIT = pd.Timestamp("2021-07-01") if HIST else pd.Timestamp("2024-12-01")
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


def load_hist():
    os.makedirs(CACHE, exist_ok=True); out = {}
    for n, s in enumerate(SYMBOLS):
        sym, parts = f"{s}USDT", []
        for ym in months():
            p = os.path.join(CACHE, f"{sym}-1h-{ym}.zip")
            if not fetch(f"{BASE}/{sym}/1h/{sym}-1h-{ym}.zip", p):
                continue
            try:
                with zipfile.ZipFile(p) as z:
                    raw = z.read(z.namelist()[0])
                df = pd.read_csv(io.BytesIO(raw), header=None)
                if not str(df.iloc[0, 0]).replace(".", "").isdigit():
                    df = df.iloc[1:]
                df = df.iloc[:, :5]; df.columns = ["t", "open", "high", "low", "close"]
                parts.append(df)
            except Exception as e:
                print(f"  bad file {p}: {e}", flush=True)
        if parts:
            d = pd.concat(parts).astype(float)
            d.index = pd.to_datetime(d.t.astype("int64"), unit="ms")
            out[s] = d[["open", "high", "low", "close"]]
        print(f"  {n+1}/{len(SYMBOLS)} {s}", flush=True)
    return out


def load_local():
    out = {}
    for f in sorted(os.listdir("taker_data")):
        if not f.endswith("_1h.csv"): continue
        d = pd.read_csv(os.path.join("taker_data", f), usecols=["open_time", "open", "high", "low", "close"])
        d.index = pd.to_datetime(d.open_time, unit="ms")
        out[f[:-7]] = d[["open", "high", "low", "close"]].astype(float)
    return out


def to_days(d):
    """clean hourly frame -> arrays shaped (days, 24) on whole UTC days; flags days with missing/frozen hours."""
    d = d[~d.index.duplicated()].sort_index()
    d = d[(d > 0).all(axis=1)]
    if len(d) < 24 * 30: return None
    first = d.index[0].ceil("D"); last = d.index[-1].floor("D")
    idx = pd.date_range(first, last, freq="1h", inclusive="left")
    if len(idx) < 24 * 30: return None
    r = d.reindex(idx)
    bad = r.close.isna().to_numpy().reshape(-1, 24).any(axis=1)
    r = r.ffill()
    O, H, L, C = (r[k].to_numpy().reshape(-1, 24) for k in ("open", "high", "low", "close"))
    flat = (H - L).sum(axis=1) <= 0           # frozen / dead days
    return dict(days=idx[::24], O=O, H=H, L=L, C=C, bad=bad | flat)


# ------------------------------------------------------------------ signals
def signals(D, adr_mode):
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    nd = len(O); rng_day = H.max(1) - L.min(1)
    adr = pd.Series(rng_day).rolling(5).mean().shift(1).to_numpy()
    rows = []
    run_hi = np.maximum.accumulate(H, axis=1); run_lo = np.minimum.accumulate(L, axis=1)
    for d in range(6, nd):
        if D["bad"][d] or D["bad"][d - 1] or not np.isfinite(adr[d]) or adr[d] <= 0: continue
        pdh, pdl = H[d - 1].max(), L[d - 1].min(); eq = (pdh + pdl) / 2; do = O[d, 0]; a = adr[d]
        rng_now = run_hi[d] - run_lo[d]
        cand = {
            "rev_short": (H[d] > pdh) & (C[d] < pdh),
            "rev_long":  (L[d] < pdl) & (C[d] > pdl),
            "cont_long": ((L[d] <= eq) & (C[d] > eq)) if do > eq else np.zeros(24, bool),
            "cont_short": ((H[d] >= eq) & (C[d] < eq)) if do < eq else np.zeros(24, bool),
        }
        for typ, m in cand.items():
            m = m.copy(); m[23] = False                         # need a next candle to enter
            if adr_mode:
                m &= (rng_now >= 0.8 * a) if typ.startswith("rev") else (rng_now < 0.8 * a)
            ks = np.nonzero(m)[0]
            if not len(ks): continue
            k = ks[0]; e = O[d, k + 1]
            if typ == "rev_short":
                side, stop, tgt = -1, run_hi[d, k] + 0.05 * a, eq
            elif typ == "rev_long":
                side, stop, tgt = 1, run_lo[d, k] - 0.05 * a, eq
            elif typ == "cont_long":
                side, stop, tgt = 1, L[d, k] - 0.05 * a, pdh
            else:
                side, stop, tgt = -1, H[d, k] + 0.05 * a, pdl
            sd = side * (e - stop) / e
            td = side * (tgt - e) / e
            if td <= 0: continue                                # target already passed
            sd = max(sd, MIN_STOP)
            rows.append((typ, d, k + 1, side, sd, td))
    return rows


def sim(D, d, k0, side, sd, td):
    """enter at open of hour k0 on day d; stop/target fractions; exit by end of day. returns R after fees."""
    O, H, L, C = D["O"][d], D["H"][d], D["L"][d], D["C"][d]
    e = O[k0]; stop = e * (1 - side * sd); tgt = e * (1 + side * td)
    for k in range(k0, 24):
        if side > 0:
            if L[k] <= stop:
                px = min(stop, O[k]) if k > k0 else stop; break
            if H[k] >= tgt: px = tgt; break
        else:
            if H[k] >= stop:
                px = max(stop, O[k]) if k > k0 else stop; break
            if L[k] <= tgt: px = tgt; break
    else:
        px = C[23]
    return (side * (px / e - 1) - 2 * FEE) / sd


def tstat(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


def main():
    rg = np.random.default_rng(12)
    raw = load_hist() if HIST else load_local()
    data = {s: D for s, d in raw.items() if (D := to_days(d)) is not None}
    print(f"{len(data)} coins, {'Binance 2019-23 (never seen)' if HIST else 'taker_data 2023-26'}\n")
    for adr_mode in (False, True):
        recs = []
        for s, D in data.items():
            good = np.nonzero(~D["bad"])[0]; good = good[good >= 6]
            for typ, d, k0, side, sd, td in signals(D, adr_mode):
                r = sim(D, d, k0, side, sd, td)
                ctrl = np.mean([sim(D, int(rd), k0, side, sd, td) for rd in rg.choice(good, 20)])
                recs.append((typ, D["days"][d], r, r - ctrl, r > 0))
        df = pd.DataFrame(recs, columns=["typ", "day", "R", "ex", "win"])
        df["month"] = df.day.dt.to_period("M")
        print(f"=== {'ADR VARIANT (secondary)' if adr_mode else 'BASE (primary)'} ===")
        print(f"  {'setup':<11} {'trades':>7} {'/wk':>5} {'win':>5} {'avg R':>7} {'vs rand':>8} {'t':>6} {'H1 ex':>7} {'H2 ex':>7}")
        for typ, g in [("ALL", df)] + list(df.groupby("typ")):
            m = g.groupby("month").ex.sum()
            h1 = g[g.day < SPLIT].ex.mean(); h2 = g[g.day >= SPLIT].ex.mean()
            weeks = (df.day.max() - df.day.min()).days / 7
            print(f"  {typ:<11} {len(g):7d} {len(g)/weeks:5.1f} {g.win.mean()*100:4.0f}% {g.R.mean():+7.3f} {g.ex.mean():+8.3f}"
                  f" {tstat(m):6.2f} {h1:+7.3f} {h2:+7.3f}")
        m = df.groupby("month").ex.sum()
        ok = tstat(m) > 2.0 and df[df.day < SPLIT].ex.mean() > 0 and df[df.day >= SPLIT].ex.mean() > 0 and df.R.mean() > 0
        print(f"  VERDICT (combined): {'PASS' if ok else 'REJECT'}")
        print("  by year: " + "  ".join(f"{y} {g.R.mean():+.3f}R" for y, g in df.groupby(df.day.dt.year)) + "\n", flush=True)


if __name__ == "__main__":
    main()
