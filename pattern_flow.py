#!/usr/bin/env python3
"""pattern_flow.py -- MarkitTick patterns + order-flow confirmation (8 Dec 2026).
Entry: pattern detected -> next open, only if the detection bar passes the flow filter (same definitions as
flow_confirm.py, measured on the detection bar): VOL volume > 1.5x prior 20-bar average; OI open interest rose
over the bar and price moved the trade's way; CVD taker buy-sell delta agrees with the side; ALL = all three.
Exit: pattern_exits X3 (1.5 ATR stop, 3 ATR trailing, max 200 bars). 4h and 12h, 25 coins with OI + taker data,
2023-26. Cells 4 filters x 2 timeframes = 8 -> bar t > 2.5, both halves > 0, average R > 0, and better than the
unfiltered patterns. USAGE python3 -u pattern_flow.py"""
import math, os, numpy as np, pandas as pd
import markittick_patterns as M, pattern_exits as PE, flow_confirm as F, v29_test as V


def load(tf):
    out = {}
    for f in sorted(os.listdir("oi_data")):
        coin = f.split("_oi_")[0]; p = f"{V.PERP}/{coin}_1h.csv"
        if not os.path.exists(p):
            continue
        k = pd.read_csv(p); k.index = pd.to_datetime(k.open_time, unit="ms"); k = k.sort_index()
        k = k[["open", "high", "low", "close", "volume", "taker_buy"]].apply(pd.to_numeric, errors="coerce").dropna()
        oi = pd.read_csv(f"oi_data/{f}"); oi.index = pd.to_datetime(oi.timestamp, unit="ms"); oi = oi.sort_index()
        k["oi"] = pd.to_numeric(oi.open_interest, errors="coerce").reindex(k.index, method="ffill", tolerance=pd.Timedelta("2h"))
        k["fund"] = np.nan
        k = k[k.index >= M.D0 - pd.Timedelta(days=150)]
        b = k.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
                                "taker_buy": "sum", "oi": "last", "fund": "sum"}).dropna(subset=["close"])
        out[coin] = b
    return out


def run(bars, filt, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        A = M.rma_atr(h, l, c); n = len(c); busy = -1; Fz = F.filters(d)
        for t, p in M.Det(o, h, l, c).run():
            if d.index[t] < M.D0 or t + 1 >= n or t + 1 <= busy:
                continue
            side = 1 if p["bull"] else -1
            if filt != "none":
                vol_ok = F.ok_at(Fz, t, side, "VOL"); oi_ok = F.ok_at(Fz, t, side, "OI"); cvd_ok = F.ok_at(Fz, t, side, "CVD")
                ok = {"VOL": vol_ok, "OI": oi_ok, "CVD": cvd_ok, "ALL": vol_ok and oi_ok and cvd_ok}[filt]
                if not ok:
                    continue
            r = PE.sim(o, h, l, c, A, t + 1, p["bull"], "X3")
            if r is None:
                continue
            ctl = [x for x in (PE.sim(o, h, l, c, A, s, p["bull"], "X3") for s in rg.integers(600, n - 2, n_ctrl)) if x is not None]
            busy = t + 1
            rows.append(dict(ts=d.index[t], r=r, ctrl=np.mean(ctl)))
    return pd.DataFrame(rows).dropna().sort_values("ts")


def main():
    rg = np.random.default_rng(44)
    for tf in ("4h", "12h"):
        bars = load(tf); print(f"\n== {tf}, {len(bars)} coins, patterns + flow, 1.5 ATR stop + 3 ATR trail ==", flush=True)
        for f in ("none", "VOL", "OI", "CVD", "ALL"):
            PE.report(f"{'unfiltered' if f == 'none' else '+ ' + f}", run(bars, f, rg), tmin=99 if f == "none" else 2.5)


if __name__ == "__main__":
    main()
