#!/usr/bin/env python3
"""
dante_st_system.py -- Dante's full Supertrend system, simulated trade by trade (6 Dec 2026).

Rules exactly as specified:
 1 Entry  main Supertrend(10,3) flips on a CLOSED candle; the DAILY Supertrend(10,3) from the last
          closed daily candle points the same way; the flip candle's volume > 1.5x its prior
          20-candle average. Enter at the next candle's open. Fail any -> skip.
 2 Stop   0.25 ATR(10) beyond the main Supertrend line; follows the line, only ever tightens.
          Hit intrabar (wick) -> filled at the stop, or at the open if the candle gaps through it.
 3 TP1    close 50% at +1.5R (R = entry - stop at entry), intrabar limit fill.
 4 After TP1: stop to break-even (or tighter); trail the rest with Supertrend(10,2): exit at the
          next open when it flips against the trade.
 5 Always: main Supertrend flips against the trade -> exit at the next open.
Same candle touching stop and TP1: stop first (we can't see inside the candle).
Fees 0.085% per side on every fill (entry, partial, exit), charged in R.
Entry timeframe isn't specified: run on 1h, 4h and 12h (3 cells -> bar t > 2.3).
Control: for every trade, 20 random entry candles on the same coin, same side, same stop distance
in %, same exit machinery. Excess = trade R - control R; monthly-clustered t; both halves > 0;
average R after fees > 0. Null: random-walk prices with real volume (fake_world).
Universe: 25 coins with volume data (taker_data), 2023-26.
USAGE  python3 -u dante_st_system.py
"""
import math, os
import numpy as np, pandas as pd
import v29_test as V, setup_lab as S, htf_st as HS

SIDE_FEE = 0.00085
D0 = pd.Timestamp("2023-01-01")


def load(tf):
    out, raw = {}, {}
    for f in sorted(os.listdir("oi_data")):
        coin = f.split("_oi_")[0]
        p = f"{V.PERP}/{coin}_1h.csv"
        if not os.path.exists(p):
            continue
        try:
            k = pd.read_csv(p)
        except Exception as e:
            print(f"  skip {coin}: {e}"); continue
        k.index = pd.to_datetime(k.open_time, unit="ms"); k = k.sort_index()
        k = k[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce").dropna()
        k = k[k.index >= D0]
        raw[coin] = k
        b = k if tf == "1h" else k.resample(tf).agg({"open": "first", "high": "max", "low": "min",
                                                     "close": "last", "volume": "sum"}).dropna()
        if len(b) > 600:
            out[coin] = b
    return out, raw


def prep(d, d1h, tf):
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    tr, fu, fl = V.supertrend(h, l, c, 10, 3.0)
    tr2, _, _ = V.supertrend(h, l, c, 10, 2.0)
    A = V.atr(h, l, c, 10)
    daily = HS.htf_dir(d1h, d.index, tf, "1D")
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


def report(label, df, tmin=2.3):
    if len(df) < 30:
        print(f"  {label:<22} too few trades ({len(df)})"); return
    df = df.assign(x=df.r - df.ctrl)
    m = df.groupby(df.ts.dt.to_period("M")).x.mean()
    t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]
    h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    weeks = max((df.ts.max() - df.ts.min()).days / 7, 1)
    ok = t > tmin and h1 > 0 and h2 > 0 and df.r.mean() > 0
    print(f"  {label:<22}{len(df):6d} trades ({len(df)/weeks:4.1f}/week)  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R"
          f"  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})"
          f"  halves {h1:+.3f} / {h2:+.3f}  median stop {df.pct.median()*100:.2f}%  hold {df.bars.median():.0f} bars  {'PASS' if ok else 'REJECT'}")
    return df


def main():
    rg = np.random.default_rng(2026)
    for tf in ("1h", "4h", "12h"):
        bars, raw = load(tf)
        print(f"\n== {tf} entries, {len(bars)} coins, 2023-26 ==")
        df = report(f"{tf} full system", run(bars, raw, tf, rg))
        if df is not None:
            g = df.groupby(df.ts.dt.year).r.agg(["count", "mean", lambda s: (s > 0).mean()])
            g.columns = ["n", "avgR", "win"]; g["avgR"] = g["avgR"].round(3); g["win"] = (g["win"] * 100).round(0)
            print("   by year:", g.to_dict("index"))
        if tf == "4h":
            for seed in (1, 2):
                fake1h = S.fake_world(raw, seed)
                for coin in fake1h:
                    fake1h[coin]["volume"] = raw[coin]["volume"].to_numpy()
                fb = {k: v.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
                      for k, v in fake1h.items()}
                report(f"fake{seed} 4h", run(fb, fake1h, "4h", rg), tmin=99)


if __name__ == "__main__":
    main()
