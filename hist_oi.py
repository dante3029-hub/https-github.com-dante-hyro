#!/usr/bin/env python3
"""hist_oi.py -- OI rank and the OI-version liquidation rebound on Binance OI history Dec 2021 - Jan 2023
(never used by anything in this project). Fixed before running (6 Dec 2026). Runs on the server.
  data     prices/funding: hist_test.download() (cached). OI: Binance daily 'metrics' files
           (data.binance.vision/data/futures/um/daily/metrics), 5-minute sum_open_interest; daily OI = the
           day's last value (same as the book: last open interest of the day). Cached in ~/binance_hist/metrics.
  OI RANK  exactly the book's sleeve: score = mean percentile rank of OI % change over 3/5/7/10/14 days (to t-1),
           long the top 5, short the bottom 5, equal weight; reported at hold 3 (the original) and hold 5 (current)
           via hist_test.run_sleeve; 0.085%/side; funding daily. Control: random scores, 40 seeds.
           Window: from 20 days after OI starts to 2023-01-31; halves split at 2022-07-01.
           PASS: both holds positive excess in both halves AND monthly t > 1.5 (14-month window)
  LIQ      the original rule: top-20 basket fell >10% over the 3 days to t-1 AND mean 3-day log OI change < -0.10
           -> long the basket 5 days, 0.17% round trip. Reported with every event (expect very few).
  python3 hist_oi.py              download (resumable, ~25k small files) then test
  python3 hist_oi.py --selftest   checks the OI scorer against hand cases"""
import os, io, sys, zlib, math, zipfile, logging, urllib.request, urllib.error, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import numpy as np, pandas as pd
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s"); log = logging.getLogger("hist_oi")
MBASE = "https://data.binance.vision/data/futures/um/daily/metrics"
MCACHE = os.path.expanduser("~/binance_hist/metrics")
D0, D1 = date(2021, 12, 1), date(2023, 1, 31)
LOOKBACKS, NSIDE, SEEDS = (3, 5, 7, 10, 14), 5, 40
def pct_change_at(OI, t, k):
    C = OI.shape[1]
    if t < k: return np.full(C, np.nan)
    now, then = OI[t], OI[t - k]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((then > 0) & np.isfinite(then) & np.isfinite(now), now / then - 1.0, np.nan)
def to_ranks(x):
    out = np.full(x.shape[0], np.nan); ok = np.isfinite(x); k = int(ok.sum())
    if k < 2: return out
    order = np.argsort(x[ok]); r = np.empty(k); r[order] = np.arange(k) / max(k - 1, 1); out[ok] = r
    return out
def oi_scores(OI, t, lookbacks=LOOKBACKS):
    C = OI.shape[1]; stack = []
    for k in lookbacks:
        chg = pct_change_at(OI, t, k)
        if np.isfinite(chg).sum() >= 4: stack.append(to_ranks(chg))
    if not stack: return np.full(C, np.nan)
    M = np.vstack(stack); out = np.full(C, np.nan); ok = np.isfinite(M).sum(axis=0) > 0
    with np.errstate(invalid="ignore"): out[ok] = np.nanmean(M[:, ok], axis=0)
    out[np.isfinite(M).sum(axis=0) < max(1, len(stack) // 2)] = np.nan
    return out
def _get(url, dest, tries=4):
    if os.path.exists(dest) or os.path.exists(dest + ".404"): return os.path.exists(dest)
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r: data = r.read()
            with open(dest + ".part", "wb") as f: f.write(data)
            os.replace(dest + ".part", dest); return True
        except urllib.error.HTTPError as e:
            if e.code == 404: open(dest + ".404", "w").close(); return False
            log.warning("HTTP %s %s (try %d)", e.code, url, k + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            log.warning("network %s: %s (try %d)", url, e, k + 1)
        time.sleep(2 * (k + 1))
    return False
def day_oi(path):
    try:
        with zipfile.ZipFile(path) as z: df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
        v = pd.to_numeric(df["sum_open_interest"], errors="coerce").dropna()
        return float(v.iloc[-1]) if len(v) else np.nan
    except Exception as e:
        log.warning("bad metrics file %s: %s", path, e); return np.nan
def download_oi(symbols):
    os.makedirs(MCACHE, exist_ok=True); days = [D0 + timedelta(d) for d in range((D1 - D0).days + 1)]
    jobs = [(s, dd) for s in symbols for dd in days]
    def one(job):
        s, dd = job; sym = f"{s}USDT"; p = os.path.join(MCACHE, f"{sym}-metrics-{dd}.zip")
        return (s, dd, day_oi(p) if _get(f"{MBASE}/{sym}/{sym}-metrics-{dd}.zip", p) else np.nan)
    out = {}; done = 0
    with ThreadPoolExecutor(8) as ex:
        for s, dd, v in ex.map(one, jobs):
            out.setdefault(s, {})[pd.Timestamp(dd)] = v; done += 1
            if done % 2000 == 0: print(f"  OI files {done}/{len(jobs)}", flush=True)
    return {s: pd.Series(v).sort_index() for s, v in out.items()}
def selftest():
    OI = np.vstack([np.full((15, 5), 100.0), [[130, 90, 100, 120, 80]]])
    s = oi_scores(OI, 15); ok1 = np.argmax(s) == 0 and np.argmin(s) == 4
    OI2 = OI.copy(); OI2[:, 2] = np.nan; s2 = oi_scores(OI2, 15); ok2 = np.isnan(s2[2]) and np.isfinite(s2[0])
    print(f"  ranks the biggest OI rise top / fall bottom: {'ok' if ok1 else 'FAIL'}   missing coin -> NaN: {'ok' if ok2 else 'FAIL'}")
    print("  SELFTEST " + ("PASSED" if ok1 and ok2 else "FAILED"))
def main():
    import hist_test as HT
    px, fn = HT.download(); P = HT.panels(px, fn); PX, R, FN, dates, coins = P["PX"], P["R"], P["FN"], P["dates"], P["coins"]
    print(f"\n  downloading Binance OI history {D0} -> {D1} for {len(coins)} coins (resumable)...", flush=True)
    oi = download_oi(coins)
    OI = pd.DataFrame({c: oi.get(c, pd.Series(dtype=float)) for c in coins}).reindex(dates).to_numpy(float)
    has = np.isfinite(OI).sum(axis=0) > 60
    first = dates[np.argmax(np.isfinite(OI).any(axis=1))]; start = first + pd.Timedelta(days=20)
    win = (dates >= start) & (dates <= pd.Timestamp(D1)); d = dates[win]; split = pd.Timestamp("2022-07-01")
    print(f"  coins with OI: {int(has.sum())}   OI from {first.date()}   test window {d[0].date()} -> {d[-1].date()}\n")
    shp = lambda x: x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0.0; ok_all = True
    for hold in (3, 5):
        real = HT.run_sleeve(lambda t: oi_scores(OI, t - 1), PX, R, FN, NSIDE, hold, hold, has)
        ctrl = np.mean([HT.run_sleeve(lambda t, g=np.random.default_rng(zlib.crc32(f"hoi{hold}{s}".encode())): g.random(len(coins)),
                                      PX, R, FN, NSIDE, hold, hold, has) for s in range(SEEDS)], axis=0)
        r, exc = real[win], (real - ctrl)[win]
        m = pd.Series(exc, index=d).resample("ME").sum(); m = m[m != 0]; t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
        h1, h2 = shp(exc[d < split]), shp(exc[d >= split]); ok = h1 > 0 and h2 > 0 and t > 1.5; ok_all &= ok
        print(f"  OI RANK hold {hold}: Sharpe {shp(r):5.2f}  random {shp(ctrl[win]):5.2f}  excess {shp(exc):+.2f}  halves {h1:+.2f} / {h2:+.2f}"
              f"  monthly t {t:+.2f} ({int((m>0).sum())}/{len(m)})  {'pass' if ok else 'FAIL'}")
    print(f"  OI RANK VERDICT: {'PASS' if ok_all else 'REJECT'}\n")
    liq = np.nanmedian(P["QV"], axis=0); top = np.argsort(np.nan_to_num(liq, nan=-1))[-20:]
    b = np.nan_to_num(np.nanmean(np.where(np.isfinite(R[:, top]), R[:, top], np.nan), axis=1))
    b3 = pd.Series(1 + b).rolling(3).apply(np.prod, raw=True).to_numpy() - 1
    with np.errstate(divide="ignore", invalid="ignore"): lo = np.log(OI); d3 = np.nanmean(lo - np.roll(lo, 3, axis=0), axis=1)
    f5 = np.array([np.prod(1 + b[t:t + 5]) - 1 if t + 5 <= len(b) else np.nan for t in range(len(b))]) - 0.0017
    ev, busy = [], -1
    for t in np.flatnonzero(win):
        if t > busy and t >= 4 and b3[t - 1] < -0.10 and np.isfinite(d3[t - 1]) and d3[t - 1] < -0.10: ev.append(t); busy = t + 4
    print(f"  LIQUIDATION REBOUND (OI version): {len(ev)} events in the window; any day avg 5-day {np.nanmean(f5[win])*100:+.2f}%")
    for e in ev: print(f"     {dates[e].date()}  basket 3-day {b3[e-1]*100:+.1f}%  OI 3-day {d3[e-1]*100:+.1f}%  next 5 days {f5[e]*100:+.2f}%")
if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit(0)
    main()
