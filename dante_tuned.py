#!/usr/bin/env python3
"""
dante_tuned.py -- per-coin tuned Supertrend settings vs 10/3, judged on 2024+ only (7 Dec 2026).

Dante's tuned table (picked on Binance spot 4h 2021-23, best profit factor) is applied unchanged.
Coins too new to tune use 10/3. Rules (same for every coin, as specified):
  daily filter  Supertrend(10,3) of the previous completed daily candle agrees (never tuned)
  entry         main Supertrend(atr_len, mult) flips on a 4h close + daily agrees + flip candle volume
                > 1.5x its prior 20-candle average + Choppiness Index(14) < 55; enter next open
  stop          main line -/+ 0.25 x ATR(atr_len); trails with the line, only tightens; intrabar
  TP1           50% at 1.5R (intrabar limit), then stop to break-even
  rest          stop = tighter of break-even, main line stop and the fast Supertrend(atr_len,
                fast_mult) line; also exit at the next open when the fast Supertrend flips
  always        exit at the next open if the main Supertrend flips against the trade
  fees          0.05% per side (Dante's number), and 0.085% per side (our usual taker + slippage)
FAIR TEST: trades entered 2024-01-01 onwards only (2023 is warm-up). Same rules with 10/3 (fast 2.0)
on the same coins as the benchmark. Per-coin comparison + overall excess over random entries.
USAGE  python3 -u dante_tuned.py
"""
import math, os
import numpy as np, pandas as pd
import v29_test as V, dante_st_system as D, regime_filter as RF, htf_st as HS

TUNED = {  # coin: (atr_len, mult, fast_mult)
    "ETH": (20, 3.5, 2.33), "SOL": (14, 2.5, 1.67), "XRP": (20, 3.5, 2.33), "AVAX": (20, 4.0, 2.67),
    "DOGE": (14, 4.0, 2.67), "LINK": (20, 3.5, 2.33), "OP": (14, 3.0, 2.00), "STX": (10, 3.5, 2.33),
    "BNB": (7, 4.0, 2.67), "ADA": (10, 4.0, 2.67), "LTC": (20, 4.0, 2.67), "DOT": (20, 3.0, 2.00),
    "NEAR": (10, 4.0, 2.67), "ATOM": (20, 3.0, 2.00), "INJ": (14, 3.5, 2.33), "UNI": (20, 4.0, 2.67),
    "AAVE": (20, 3.0, 2.00), "FIL": (10, 4.0, 2.67), "TRX": (10, 4.0, 2.67),
    # listed but not in local data: BTC, ICP, GALA, SAND
}
NEW = ["ARB", "APT", "WLD", "ORDI", "SUI"]          # ENA not in local data
DEFAULT = (10, 3.0, 2.0)
JUDGE_FROM = pd.Timestamp("2024-01-01")


def load():
    out, raw = {}, {}
    for coin in list(TUNED) + NEW:
        p = f"{V.PERP}/{coin}_1h.csv"
        if not os.path.exists(p):
            print(f"  {coin}: no local data"); continue
        try:
            k = pd.read_csv(p)
        except Exception as e:
            print(f"  skip {coin}: {e}"); continue
        k.index = pd.to_datetime(k.open_time, unit="ms"); k = k.sort_index()
        k = k[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce").dropna()
        raw[coin] = k
        out[coin] = k.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return out, raw


def prep(d, d1h, params):
    n_atr, mult, fmult = params
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    tr, fu, fl = V.supertrend(h, l, c, n_atr, mult)
    tr2, fu2, fl2 = V.supertrend(h, l, c, n_atr, fmult)
    return dict(o=o, h=h, l=l, c=c, v=v, tr=tr, fu=fu, fl=fl, tr2=tr2, fu2=fu2, fl2=fl2,
                A=V.atr(h, l, c, n_atr), daily=HS.htf_dir(d1h, d.index, "4h", "1D"),
                vavg=pd.Series(v).rolling(20).mean().shift(1).to_numpy(), chop=RF.chop(h, l, c, 14))


def simulate(P, i, side, stop0, fee):
    o, h, l, c = P["o"], P["h"], P["l"], P["c"]
    n = len(c); e_i = i + 1
    if e_i >= n - 1:
        return None
    e = o[e_i]; risk = (e - stop0) * side
    if not (np.isfinite(e) and risk > 0):
        return None
    tp1 = e + side * 1.5 * risk
    stop = stop0; size = 1.0; pnl = 0.0; fills = 1; got = False; exit_next = False
    for j in range(e_i, n):
        if exit_next:
            pnl += size * side * (o[j] - e); fills += 1
            return pnl / risk - fills * fee * e / risk, j
        if (l[j] <= stop) if side > 0 else (h[j] >= stop):
            px = min(stop, o[j]) if side > 0 else max(stop, o[j])
            if j == e_i:
                px = stop if (side > 0 and o[j] > stop) or (side < 0 and o[j] < stop) else o[j]
            pnl += size * side * (px - e); fills += 1
            return pnl / risk - fills * fee * e / risk, j
        if not got and ((h[j] >= tp1) if side > 0 else (l[j] <= tp1)):
            pnl += 0.5 * side * (tp1 - e); size = 0.5; fills += 1; got = True
            stop = max(stop, e) if side > 0 else min(stop, e)
        # trail at the candle close (only tightens)
        line = P["fl"][j] if side > 0 else P["fu"][j]
        if np.isfinite(line) and np.isfinite(P["A"][j]) and P["tr"][j] == side:
            ns = line - side * 0.25 * P["A"][j]
            stop = max(stop, ns) if side > 0 else min(stop, ns)
        if got:
            fl_ = P["fl2"][j] if side > 0 else P["fu2"][j]
            if np.isfinite(fl_) and P["tr2"][j] == side:
                stop = max(stop, fl_) if side > 0 else min(stop, fl_)
        if P["tr"][j] == -side:
            exit_next = True
        elif got and P["tr2"][j] == -side and P["tr2"][j - 1] == side:
            exit_next = True
    pnl += size * side * (c[n - 1] - e); fills += 1
    return pnl / risk - fills * fee * e / risk, n - 1


def run(bars, raw, use_tuned, fee, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        params = TUNED.get(coin, DEFAULT) if use_tuned else DEFAULT
        P = prep(d, raw[coin], params); n = len(d); busy = -1; tr = P["tr"]
        for i in range(25, n - 2):
            if d.index[i] < JUDGE_FROM or i <= busy or tr[i] == tr[i - 1] or tr[i] == 0 or tr[i - 1] == 0:
                continue
            side = int(tr[i])
            if not (np.isfinite(P["daily"][i]) and P["daily"][i] == side):
                continue
            if not (np.isfinite(P["vavg"][i]) and P["v"][i] > 1.5 * P["vavg"][i]):
                continue
            if not (np.isfinite(P["chop"][i]) and P["chop"][i] < 55):
                continue
            line = P["fl"][i] if side > 0 else P["fu"][i]
            if not (np.isfinite(line) and np.isfinite(P["A"][i])):
                continue
            stop0 = line - side * 0.25 * P["A"][i]
            res = simulate(P, i, side, stop0, fee)
            if res is None:
                continue
            r, busy = res
            pct = abs(P["o"][i + 1] - stop0) / P["o"][i + 1]
            lo = max(30, int(np.searchsorted(d.index, JUDGE_FROM)))
            ctl = [x[0] for x in (simulate(P, s, side, P["o"][s + 1] * (1 - side * pct), fee)
                                   for s in rg.integers(lo, n - 50, n_ctrl)) if x]
            rows.append((d.index[i], coin, side, r, float(np.mean(ctl)) if ctl else np.nan))
    return pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl"]).dropna().sort_values("ts")


def pf(r):
    w, l = r[r > 0].sum(), -r[r < 0].sum()
    return w / l if l > 0 else np.inf


def summary(label, df):
    df = df.assign(x=df.r - df.ctrl)
    m = df.groupby(df.ts.dt.to_period("M")).x.mean()
    t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]
    print(f"  {label:<30}{len(df):5d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  PF {pf(df.r):.2f}"
          f"  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  halves {df.x[df.ts<mid].mean():+.3f} / {df.x[df.ts>=mid].mean():+.3f}")


def main():
    bars, raw = load()
    print(f"{len(bars)} coins; judged on trades entered {JUDGE_FROM.date()} -> end of data\n")
    for fee in (0.0005, 0.00085):
        print(f"== fees {fee*100:.3f}% per side ==")
        res = {}
        for use_tuned in (True, False):
            res[use_tuned] = run(bars, raw, use_tuned, fee, np.random.default_rng(7))
            summary("TUNED per coin" if use_tuned else "default 10/3 everywhere", res[use_tuned])
        tu, de = res[True], res[False]
        tuned_coins = [c for c in TUNED if c in bars]
        a = tu[tu.coin.isin(tuned_coins)]; b = de[de.coin.isin(tuned_coins)]
        summary("  tuned coins only: TUNED", a); summary("  tuned coins only: 10/3", b)
        if fee == 0.0005:
            rows = []
            for c in tuned_coins:
                x, y = a[a.coin == c].r, b[b.coin == c].r
                rows.append((c, len(x), x.mean(), pf(x), len(y), y.mean(), pf(y)))
            t = pd.DataFrame(rows, columns=["coin", "n_tuned", "avgR_tuned", "PF_tuned", "n_10/3", "avgR_10/3", "PF_10/3"]).set_index("coin")
            better = (t.avgR_tuned > t["avgR_10/3"]).sum()
            print("\n  per coin, 2024+ (fees 0.05%):")
            print(t.round(2).to_string())
            print(f"\n  tuned beats 10/3 on {better} of {len(t)} coins (avg R per trade)")
        print()


if __name__ == "__main__":
    main()
