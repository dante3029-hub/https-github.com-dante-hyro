#!/usr/bin/env python3
"""
dante_st_hist.py -- Dante's full Supertrend system (dante_st_system.py) on data it has never seen:
Binance USDT-M futures Sep 2019 -> Jan 2023, 4h candles, dead coins included. Self-contained: needs
only numpy + pandas. Downloads ~2,400 small files (4h klines) to ~/binance_hist.

Rules identical to dante_st_system.py (nothing re-chosen), 4h entries only (the cell that passed):
  entry  main Supertrend(10,3) flip on a closed 4h candle + daily Supertrend(10,3) of the last closed
         daily candle agrees + flip candle volume > 1.5x prior 20-candle average; enter next open
  stop   0.25 ATR(10) beyond the main line, follows it, only tightens; intrabar, gaps fill at the open
  TP1    50% at +1.5R; then stop to break-even and trail the rest with Supertrend(10,2) flip
  always exit at the next open if the main Supertrend flips against the trade
  fees   0.085% per side per fill
PRE-REGISTERED VERDICT: monthly-clustered excess over random entries t > 2.0, excess positive in
both halves (H1 Sep 2019 - Jun 2021, H2 Jul 2021 - Jan 2023), average R after fees > 0.

PRE-REGISTERED 12h CHECK (added 7 Dec, after the 4h pass, before any 12h 2019-23 result): same rules
on 12h entries, same verdict bar (t > 2.0, both halves > 0, average R > 0).

USAGE  python3 dante_st_hist.py            (download + test, 4h)
       python3 dante_st_hist.py --tf 12h   (same, 12h entries)
       python3 dante_st_hist.py --null     (also random-walk prices with real volume)
       python3 dante_st_hist.py --selftest (offline, fake data only)
"""
import io, math, os, sys, time, urllib.error, urllib.request, zipfile
from datetime import date
import numpy as np, pandas as pd

BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
CACHE = os.path.expanduser("~/binance_hist")
START, END = date(2019, 9, 1), date(2023, 1, 31)
SPLIT = pd.Timestamp("2021-07-01")
SIDE_FEE = 0.00085
TF = "12h" if "--tf" in sys.argv and sys.argv[sys.argv.index("--tf") + 1] == "12h" else "4h"
SYMBOLS = """BTC ETH BNB XRP ADA DOGE SOL DOT AVAX MATIC LINK LTC BCH TRX ETC XLM ATOM
FIL UNI AAVE SUSHI EOS XTZ THETA VET ALGO NEAR FTM SAND MANA AXS LUNA FTT SRM CHZ ENJ
ZEC DASH XMR COMP SNX 1INCH CRV GRT ICP EGLD KSM WAVES ONE ZIL NEO IOTA QTUM ONT BAT
OMG RUNE KAVA ALPHA""".split()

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


def atr(h, l, c, n=14):
    tr = np.zeros(len(c))
    tr[0] = h[0] - l[0]
    for i in range(1, len(c)):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    out = np.full(len(c), np.nan)
    if len(c) > n:
        out[n] = tr[1:n + 1].mean()
        for i in range(n + 1, len(c)):
            out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def supertrend(h, l, c, period, mult):
    a = atr(h, l, c, period)
    hl2 = (h + l) / 2.0
    ub = hl2 + mult * a
    lb = hl2 - mult * a
    fu = np.full(len(c), np.nan); fl = np.full(len(c), np.nan)
    tr = np.zeros(len(c), dtype=int)
    start = period + 1
    if len(c) <= start:
        return tr, fu, fl
    fu[start] = ub[start]; fl[start] = lb[start]; tr[start] = 1
    for i in range(start + 1, len(c)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if tr[i - 1] == 1:
            tr[i] = -1 if c[i] < fl[i] else 1
        else:
            tr[i] = 1 if c[i] > fu[i] else -1
    return tr, fu, fl



def supertrend_dir(H, L, C, n=10, mult=3.0):
    """TradingView ta.supertrend(3, 10) direction per bar: +1 up, -1 down."""
    T = len(C)
    d = np.full(T, np.nan)
    pc = np.r_[np.nan, C[:-1]]
    tr = np.nanmax(np.vstack([H - L, np.abs(H - pc), np.abs(L - pc)]), axis=0)
    atr = np.full(T, np.nan)
    first = np.flatnonzero(np.isfinite(tr) & np.isfinite(C))
    if len(first) < n + 2:
        return d
    s = first[0]
    a = np.nan
    up_prev = dn_prev = np.nan
    dir_prev = 1.0
    cnt = 0
    for i in range(s, T):
        if not (np.isfinite(H[i]) and np.isfinite(L[i]) and np.isfinite(C[i])):
            continue
        cnt += 1
        a = tr[i] if not np.isfinite(a) else (a * (n - 1) + tr[i]) / n
        if cnt < n:
            continue
        hl2 = (H[i] + L[i]) / 2
        up, dn = hl2 - mult * a, hl2 + mult * a
        if np.isfinite(up_prev) and np.isfinite(pc[i]):
            up = max(up, up_prev) if pc[i] > up_prev else up
            dn = min(dn, dn_prev) if pc[i] < dn_prev else dn
            if dir_prev < 0 and C[i] > dn_prev:
                dir_prev = 1.0
            elif dir_prev > 0 and C[i] < up_prev:
                dir_prev = -1.0
        up_prev, dn_prev = up, dn
        d[i] = dir_prev
    return d


def htf_dir(dfine, ltf_index, ltf, htf):
    """Supertrend direction of the last CLOSED htf bar, aligned to each ltf bar's close."""
    hb = dfine.resample(htf).agg({"high": "max", "low": "min", "close": "last"}).dropna()
    st = supertrend_dir(hb.high.to_numpy(float), hb.low.to_numpy(float), hb.close.to_numpy(float))
    known_at = hb.index + pd.Timedelta(htf)
    s = pd.Series(st, index=known_at).sort_index()
    ltf_close = ltf_index + pd.Timedelta(ltf)
    return s.reindex(s.index.union(ltf_close)).ffill().reindex(ltf_close).to_numpy()



def prep(d, d1h, tf):
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    tr, fu, fl = supertrend(h, l, c, 10, 3.0)
    tr2, _, _ = supertrend(h, l, c, 10, 2.0)
    A = atr(h, l, c, 10)
    daily = htf_dir(d1h, d.index, tf, "1D")
    vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    return dict(o=o, h=h, l=l, c=c, v=v, tr=tr, fu=fu, fl=fl, tr2=tr2, A=A, daily=daily, vavg=vavg)


def stop_from_line(P, j, side):
    line = P["fl"][j] if side > 0 else P["fu"][j]
    a = P["A"][j]
    if not (np.isfinite(line) and np.isfinite(a)):
        return np.nan
    return line - side * 0.25 * a


def simulate(P, i, side, stop0):
    """Trade entered at the open of bar i+1. Returns (R after fees, exit bar) or None."""
    o, h, l, c = P["o"], P["h"], P["l"], P["c"]
    n = len(c); e_i = i + 1
    if e_i >= n - 1:
        return None
    e = o[e_i]; risk = (e - stop0) * side
    if not (np.isfinite(e) and risk > 0):
        return None
    tp1 = e + side * 1.5 * risk
    stop = stop0; size = 1.0; pnl = 0.0; fills = 1; got_tp1 = False
    exit_next = False
    for j in range(e_i, n):
        if exit_next:                                            # exit at this open
            pnl += size * side * (o[j] - e); fills += 1
            return pnl / risk - fills * SIDE_FEE * e / risk, j
        # stop (checked first: we can't see inside the candle)
        hit = (l[j] <= stop) if side > 0 else (h[j] >= stop)
        if hit:
            px = min(stop, o[j]) if side > 0 else max(stop, o[j])
            if j == e_i:
                px = stop if (side > 0 and o[j] > stop) or (side < 0 and o[j] < stop) else o[j]
            pnl += size * side * (px - e); fills += 1
            return pnl / risk - fills * SIDE_FEE * e / risk, j
        if not got_tp1 and ((h[j] >= tp1) if side > 0 else (l[j] <= tp1)):
            pnl += 0.5 * side * (tp1 - e); size = 0.5; fills += 1; got_tp1 = True
            stop = max(stop, e) if side > 0 else min(stop, e)    # break-even
        # end of candle: update the trailing stop from this closed candle (only tightens)
        ns = stop_from_line(P, j, side)
        if np.isfinite(ns) and P["tr"][j] == side:
            stop = max(stop, ns) if side > 0 else min(stop, ns)
        if P["tr"][j] == -side:                                  # rule 5
            exit_next = True
        elif got_tp1 and j > 0 and P["tr2"][j] == -side and P["tr2"][j - 1] == side:   # rule 4
            exit_next = True
    pnl += size * side * (c[n - 1] - e); fills += 1
    return pnl / risk - fills * SIDE_FEE * e / risk, n - 1


def run(bars, raw, tf, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        P = prep(d, raw[coin], tf); n = len(d); busy = -1
        tr = P["tr"]
        for i in range(21, n - 2):
            if i <= busy or tr[i] == tr[i - 1] or tr[i] == 0 or tr[i - 1] == 0:
                continue
            side = int(tr[i])
            if not (np.isfinite(P["daily"][i]) and P["daily"][i] == side):
                continue
            if not (np.isfinite(P["vavg"][i]) and P["v"][i] > 1.5 * P["vavg"][i]):
                continue
            stop0 = stop_from_line(P, i, side)
            if not np.isfinite(stop0):
                continue
            res = simulate(P, i, side, stop0)
            if res is None:
                continue
            r, busy = res
            pct = abs(P["o"][i + 1] - stop0) / P["o"][i + 1]
            ctl = []
            for s in rg.integers(30, n - 50, n_ctrl):
                st = P["o"][s + 1] * (1 - side * pct)
                cr = simulate(P, s, side, st)
                if cr is not None:
                    ctl.append(cr[0])
            rows.append((d.index[i], coin, side, r, float(np.mean(ctl)) if ctl else np.nan, busy - i, pct))
    return pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl", "bars", "pct"]).dropna().sort_values("ts")


def report(label, df, tmin=2.0):
    if len(df) < 30:
        print(f"  {label:<22} too few trades ({len(df)})"); return
    df = df.assign(x=df.r - df.ctrl)
    m = df.groupby(df.ts.dt.to_period("M")).x.mean()
    t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = SPLIT
    h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    weeks = max((df.ts.max() - df.ts.min()).days / 7, 1)
    ok = t > tmin and h1 > 0 and h2 > 0 and df.r.mean() > 0
    print(f"  {label:<22}{len(df):6d} trades ({len(df)/weeks:4.1f}/week)  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R"
          f"  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})"
          f"  halves {h1:+.3f} / {h2:+.3f}  median stop {df.pct.median()*100:.2f}%  hold {df.bars.median():.0f} bars  {'PASS' if ok else 'REJECT'}")
    return df



def fake_world(real, seed):
    """random-walk prices with each coin's volatility; real volume kept."""
    g = np.random.default_rng(seed); out = {}
    for coin, d in real.items():
        n = len(d); sig = np.log(d.close).diff().std()
        tick = 100 * np.exp(np.cumsum(g.normal(0, sig / math.sqrt(12), n * 12 + 1)))
        seg = np.lib.stride_tricks.sliding_window_view(tick, 13)[::12][:n]
        out[coin] = pd.DataFrame({"open": seg[:, 0], "high": seg.max(axis=1), "low": seg.min(axis=1),
                                  "close": seg[:, -1], "volume": d["volume"].to_numpy()}, index=d.index)
    return out


def main():
    rg = np.random.default_rng(2019)
    if "--selftest" in sys.argv:
        idx = pd.date_range("2019-09-01", "2023-01-31", freq="4h")
        base = {}
        for i in range(6):
            g = np.random.default_rng(i)
            base[f"C{i}"] = pd.DataFrame({"close": np.exp(g.normal(0, 0.012, len(idx)).cumsum()) * 100,
                                          "volume": g.lognormal(10, 0.5, len(idx))}, index=idx)
        fake = fake_world(base, 1)
        print("selftest on random-walk 4h bars (expect no edge, no crash):")
        report("fake 4h full system", run(fake, fake, TF, rg), tmin=99)
        return
    print(f"Downloading / loading {TF} Binance futures {START} -> {END} into {CACHE} ...", flush=True)
    bars = load()
    print(f"\n{len(bars)} coins loaded (dead coins included)\n")
    print(f"== Dante Supertrend system, {TF} entries, 2019-23 (never seen) ==")
    df = report(f"{TF} full system", run(bars, bars, TF, rg))
    if df is not None:
        g = df.groupby(df.ts.dt.year).r.agg(["count", "mean", lambda s: (s > 0).mean()])
        g.columns = ["n", "avgR", "win"]
        print("   by year:", {int(k): {"n": int(v.n), "avgR": round(float(v.avgR), 3), "win%": round(100 * float(v.win))} for k, v in g.iterrows()})
    if "--null" in sys.argv:
        print("\n== null: random-walk prices, real volume ==")
        for seed in (1, 2):
            fk = fake_world(bars, seed)
            report(f"fake{seed} {TF}", run(fk, fk, TF, rg), tmin=99)


if __name__ == "__main__":
    main()
