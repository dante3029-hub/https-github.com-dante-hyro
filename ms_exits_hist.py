#!/usr/bin/env python3
"""
ms_exits_hist.py -- the 12h Supertrend + structure entry with the engulfing exit, on data it has
never seen: Binance USDT-M futures Sep 2019 -> Jan 2023 (2021 bull, 2022 crash, LUNA, FTX; dead
coins included). Self-contained: needs only numpy + pandas. Downloads ~2,400 small files to
~/binance_hist (12h klines, public data.binance.vision).

Rules fixed before this run, identical to ms_exits.py on 2023-26 (nothing re-chosen):
  entry   Supertrend(10,3) direction and Leviathan market-structure direction (swing 10, close
          BOS) START agreeing on a 12h close -> long / short; no re-entry inside one agreement
  exits   PRIMARY  E2: 24/7 engulfing against the trade (prior candle with the trade, this one
                   against it closing beyond the prior open) OR a close through the last
                   confirmed swing low (long) / high (short)
          also shown: E0 exit on Supertrend/structure disagreement, E3 3xATR chandelier
  book    each coin sized by 1 / trailing 30-bar vol, equal across coins, 0.085% per side
  control the same positions circularly shifted (20 draws per coin)
  PRIMARY B (added 6 Dec after regime_filter.py, fixed before this run): E2, but a trade is only
          taken if ADX(14) > 25 on its entry bar; exits unchanged
  PRIMARY C (added 6 Dec after flow_confirm.py, fixed before this run): E2, but a trade is only
          taken if the entry bar's volume > 1.5x its 20-bar average (prior bars); exits unchanged
  verdict PRIMARY E2, B and C, each: monthly-clustered excess t > 2.0 AND excess positive in both halves
          (H1 Sep 2019 - Jun 2021, H2 Jul 2021 - Jan 2023) AND Sharpe > 0
  null    the same on random-walk bars (--null), should show no edge

USAGE  python3 ms_exits_hist.py            (download + test, ~10-20 min first time)
       python3 ms_exits_hist.py --null     (also run the random-walk null)
       python3 ms_exits_hist.py --selftest (offline, fake data only)
"""
import io, math, os, sys, time, urllib.error, urllib.request, zipfile
from datetime import date
import numpy as np, pandas as pd

BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
CACHE = os.path.expanduser("~/binance_hist")
START, END = date(2019, 9, 1), date(2023, 1, 31)
SPLIT = pd.Timestamp("2021-07-01")
SIDE_FEE, SWING, TF = 0.00085, 10, "12h"
SYMBOLS = """BTC ETH BNB XRP ADA DOGE SOL DOT AVAX MATIC LINK LTC BCH TRX ETC XLM ATOM
FIL UNI AAVE SUSHI EOS XTZ THETA VET ALGO NEAR FTM SAND MANA AXS LUNA FTT SRM CHZ ENJ
ZEC DASH XMR COMP SNX 1INCH CRV GRT ICP EGLD KSM WAVES ONE ZIL NEO IOTA QTUM ONT BAT
OMG RUNE KAVA ALPHA""".split()


# ------------------------------------------------------------------ data
def months():
    y, m = START.year, START.month
    while (y, m) <= (END.year, END.month):
        yield f"{y}-{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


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


def load():
    os.makedirs(CACHE, exist_ok=True)
    bars = {}
    for i, s in enumerate(SYMBOLS):
        sym, parts = f"{s}USDT", []
        for ym in months():
            p = os.path.join(CACHE, f"{sym}-{TF}-{ym}.zip")
            if not fetch(f"{BASE}/{sym}/{TF}/{sym}-{TF}-{ym}.zip", p):
                continue
            try:
                with zipfile.ZipFile(p) as z:
                    raw = z.read(z.namelist()[0])
                df = pd.read_csv(io.BytesIO(raw), header=None)
                if not str(df.iloc[0, 0]).replace(".", "").isdigit():
                    df = df.iloc[1:]
                df = df.iloc[:, :6]; df.columns = ["t", "open", "high", "low", "close", "volume"]
                parts.append(df)
            except Exception as e:
                print(f"  bad file {p}: {e}", flush=True)
        if not parts:
            continue
        d = pd.concat(parts).astype(float)
        d.index = pd.to_datetime(d.t.astype("int64"), unit="ms"); d = d[~d.index.duplicated()].sort_index()
        d = d[["open", "high", "low", "close", "volume"]]
        d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
        if len(d) > 300:
            bars[s] = d
        print(f"  {i+1}/{len(SYMBOLS)} {s}: {len(d)} bars", flush=True)
    return bars


# ------------------------------------------------------------------ indicators (same as 2023-26)
def atr14(h, l, c):
    pc = np.r_[np.nan, c[:-1]]
    return pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).ewm(alpha=1/14, adjust=False).mean().to_numpy()


def supertrend_dir(H, L, C, n=10, mult=3.0):
    T = len(C); d = np.full(T, np.nan); pc = np.r_[np.nan, C[:-1]]
    tr = np.nanmax(np.vstack([H - L, np.abs(H - pc), np.abs(L - pc)]), axis=0)
    a = np.nan; up_prev = dn_prev = np.nan; dir_prev = 1.0; cnt = 0
    for i in range(T):
        if not (np.isfinite(H[i]) and np.isfinite(L[i]) and np.isfinite(C[i])):
            continue
        cnt += 1
        a = tr[i] if not np.isfinite(a) else (a * (n - 1) + tr[i]) / n
        if cnt < n:
            continue
        hl2 = (H[i] + L[i]) / 2; up, dn = hl2 - mult * a, hl2 + mult * a
        if np.isfinite(up_prev) and np.isfinite(pc[i]):
            up = max(up, up_prev) if pc[i] > up_prev else up
            dn = min(dn, dn_prev) if pc[i] < dn_prev else dn
            if dir_prev < 0 and C[i] > dn_prev: dir_prev = 1.0
            elif dir_prev > 0 and C[i] < up_prev: dir_prev = -1.0
        up_prev, dn_prev = up, dn; d[i] = dir_prev
    return d


def adx(h, l, c, n=14):
    """Wilder ADX. Returns an array aligned to the bars."""
    up = h[1:] - h[:-1]
    dn = l[:-1] - l[1:]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum(h[1:] - l[1:],
                    np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    out = np.full(len(c), np.nan)
    if len(c) < 2 * n + 2:
        return out
    atr_s = tr[:n].sum(); p_s = pdm[:n].sum(); n_s = ndm[:n].sum()
    dx_hist = []
    for i in range(n, len(tr)):
        atr_s = atr_s - atr_s / n + tr[i]
        p_s = p_s - p_s / n + pdm[i]
        n_s = n_s - n_s / n + ndm[i]
        if atr_s <= 0:
            continue
        pdi = 100 * p_s / atr_s; ndi = 100 * n_s / atr_s
        s = pdi + ndi
        dx = 100 * abs(pdi - ndi) / s if s > 0 else 0.0
        dx_hist.append(dx)
        if len(dx_hist) == n:
            out[i + 1] = float(np.mean(dx_hist))
        elif len(dx_hist) > n:
            out[i + 1] = (out[i] * (n - 1) + dx) / n
    return out


def gate(pos, ok):
    """keep a trade (a run of one non-zero side) only if `ok` was true on its first bar."""
    out = pos.copy(); keep = False
    for t in range(len(pos)):
        p = pos[t]
        if not np.isfinite(p):
            continue
        prev = pos[t - 1] if t > 0 and np.isfinite(pos[t - 1]) else 0.0
        if p != 0 and p != prev:
            keep = bool(ok[t]) if np.isfinite(ok[t]) else False
        if p != 0 and not keep:
            out[t] = 0.0
    return out


def structure(h, l, c, n):
    """Leviathan market structure: direction of the last close-BOS, plus last confirmed swings."""
    T = len(c); sdir = np.full(T, np.nan); lh = np.full(T, np.nan); ll = np.full(T, np.nan)
    ph = pl = np.nan; ha = la = False; d = np.nan
    for t in range(2 * n, T):
        k = t - n
        if h[k] > h[k - n:k].max() and h[k] >= h[k + 1:t + 1].max(): ph = h[k]; ha = True
        if l[k] < l[k - n:k].min() and l[k] <= l[k + 1:t + 1].min(): pl = l[k]; la = True
        if ha and c[t] > ph: d = 1.0; ha = False
        if la and c[t] < pl: d = -1.0; la = False
        sdir[t], lh[t], ll[t] = d, ph, pl
    return sdir, lh, ll


def positions(kind, o, h, l, c, v=None):
    if kind == "E2VOL":
        vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
        with np.errstate(invalid="ignore"):
            ok = (v > 1.5 * vavg).astype(float)
        return gate(positions("E2", o, h, l, c), ok)
    if kind == "E2ADX":
        with np.errstate(invalid="ignore"):
            ok = (adx(h, l, c, 14) > 25).astype(float)
        return gate(positions("E2", o, h, l, c), ok)
    sdir, lh, ll = structure(h, l, c, SWING)
    st = supertrend_dir(h, l, c)
    agree = np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan)
    A = atr14(h, l, c)
    pos = np.full(len(c), np.nan); cur = 0.0; best = np.nan; trail = np.nan
    for t in range(1, len(c)):
        if not np.isfinite(agree[t]):
            continue
        if cur != 0:
            side = cur
            stop = ll[t] if side > 0 else lh[t]
            broke = np.isfinite(stop) and (c[t] < stop if side > 0 else c[t] > stop)
            if kind == "E0":
                out = agree[t] != side
            elif kind == "E2":
                engulf = (side > 0 and c[t-1] > o[t-1] and c[t] < o[t] and c[t] < o[t-1]) or \
                         (side < 0 and c[t-1] < o[t-1] and c[t] > o[t] and c[t] > o[t-1])
                out = engulf or broke
            else:  # E3
                best = max(best, c[t]) if side > 0 else min(best, c[t])
                if np.isfinite(A[t]):
                    cand = best - side * 3 * A[t]
                    trail = cand if not np.isfinite(trail) else (max(trail, cand) if side > 0 else min(trail, cand))
                out = np.isfinite(trail) and (c[t] < trail if side > 0 else c[t] > trail)
            if out:
                cur = 0.0
        fresh = np.isfinite(agree[t - 1]) and agree[t] != 0 and agree[t] != agree[t - 1]
        if cur == 0 and fresh:
            cur = agree[t]; best = c[t]; trail = np.nan
        pos[t] = cur
    return pos


# ------------------------------------------------------------------ book
def coin_pnl(d, pos):
    r = d.close.pct_change(); p = pd.Series(pos, index=d.index).shift(1)
    vol = r.rolling(30, min_periods=20).std().shift(1)
    w = (p / vol).replace([np.inf, -np.inf], np.nan) / 100.0
    return w * r - w.diff().abs().fillna(0) * SIDE_FEE, p


def evaluate(bars, kind, rg, n_ctrl=20):
    sig, ctl, trades = {}, {}, 0
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        v = d["volume"].to_numpy(float) if "volume" in d else None
        pos = positions(kind, o, h, l, c, v)
        s, p = coin_pnl(d, pos); sig[coin] = s; trades += int((p.diff().abs() > 0).sum())
        v = np.where(np.isfinite(pos))[0]
        if len(v) < 100:
            continue
        draws = []
        for k in rg.integers(len(v) // 10, len(v) - len(v) // 10, n_ctrl):
            sh = np.full(len(pos), np.nan); sh[v] = np.roll(pos[v], k); draws.append(coin_pnl(d, sh)[0])
        ctl[coin] = pd.concat(draws, axis=1).mean(axis=1)
    s = pd.DataFrame(sig).resample("D").sum().mean(axis=1)
    c = pd.DataFrame(ctl).resample("D").sum().mean(axis=1).reindex(s.index).fillna(0)
    keep = s.index >= s.index[0] + pd.Timedelta(days=60)
    return s[keep], c[keep], trades


def report(label, s, c, trades, primary):
    x = s - c; mo = x.groupby(x.index.to_period("M")).sum()
    t = mo.mean() / (mo.std(ddof=1) / math.sqrt(len(mo)))
    sr = lambda y: y.mean() / y.std() * math.sqrt(365) if y.std() > 0 else 0.0
    h1, h2 = x[x.index < SPLIT].mean(), x[x.index >= SPLIT].mean()
    eq = (1 + s / s.std() * 0.15 / math.sqrt(365)).cumprod()
    ok = t > 2.0 and h1 > 0 and h2 > 0 and sr(s) > 0
    tag = ("PASS" if ok else "REJECT") if primary else "(info)"
    print(f"  {label:<30} Sharpe {sr(s):+.2f} (H1 {sr(s[s.index < SPLIT]):+.2f} / H2 {sr(s[s.index >= SPLIT]):+.2f})"
          f"  random timing {sr(c):+.2f}  excess t {t:+.2f} ({int((mo>0).sum())}/{len(mo)} months)"
          f"  excess halves {'+' if h1>0 else '-'}/{'+' if h2>0 else '-'}  trades {trades}  DD@15%vol {(eq/eq.cummax()-1).min()*100:.0f}%  {tag}",
          flush=True)


def fake_world(real, seed):
    g = np.random.default_rng(seed); out = {}
    for coin, d in real.items():
        n = len(d); sig = np.log(d.close).diff().std()
        tick = 100 * np.exp(np.cumsum(g.normal(0, sig / math.sqrt(12), n * 12 + 1)))
        seg = np.lib.stride_tricks.sliding_window_view(tick, 13)[::12][:n]
        out[coin] = pd.DataFrame({"open": seg[:, 0], "high": seg.max(axis=1), "low": seg.min(axis=1), "close": seg[:, -1]}, index=d.index)
        if "volume" in d:
            out[coin]["volume"] = d["volume"].to_numpy()     # real volume, fake prices
    return out


def run(bars, rg, prefix=""):
    report(f"{prefix}E2 engulfing or swing (PRIMARY)", *evaluate(bars, "E2", rg), primary=not prefix)
    report(f"{prefix}E2 + ADX(14)>25 entry (PRIMARY B)", *evaluate(bars, "E2ADX", rg), primary=not prefix)
    if all("volume" in d for d in bars.values()):
        report(f"{prefix}E2 + volume>1.5x avg entry (PRIMARY C)", *evaluate(bars, "E2VOL", rg), primary=not prefix)
    report(f"{prefix}E0 ST/MS disagree", *evaluate(bars, "E0", rg), primary=False)
    report(f"{prefix}E3 3 ATR chandelier", *evaluate(bars, "E3", rg), primary=False)


def main():
    rg = np.random.default_rng(1912)
    if "--selftest" in sys.argv:
        idx = pd.date_range("2019-09-01", "2023-01-31", freq="12h")
        base = {f"C{i}": pd.DataFrame({"close": np.ones(len(idx))}, index=idx) for i in range(6)}
        base = {k: v.assign(close=np.exp(np.random.default_rng(i).normal(0, 0.03, len(idx)).cumsum()) * 100,
                            volume=np.random.default_rng(100 + i).lognormal(10, 0.5, len(idx)))
                for i, (k, v) in enumerate(base.items())}
        print("selftest on random-walk bars (expect no edge, no crash):")
        run(fake_world(base, 1), rg, prefix="fake ")
        return
    print(f"Downloading / loading 12h Binance futures {START} -> {END} into {CACHE} ...", flush=True)
    bars = load()
    print(f"\n{len(bars)} coins loaded (dead coins included)\n")
    print(f"== 12h Supertrend + structure, swing {SWING}, 2019-23 (never seen) ==")
    run(bars, rg)
    if "--null" in sys.argv:
        print("\n== null: random-walk bars with each coin's volatility ==")
        for seed in (1, 2):
            run(fake_world(bars, seed), rg, prefix=f"fake{seed} ")


if __name__ == "__main__":
    main()
