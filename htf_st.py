#!/usr/bin/env python3
"""
htf_st.py -- only trade the way Supertrend points on a timeframe 4-6x higher (6 Dec 2026).

System (unchanged): Supertrend(10,3) + structure (swing 10) entry, engulfing / swing exit (ms_exits E2).
Higher-timeframe filter: a trade is TAKEN only if Supertrend(10,3) on the higher timeframe points the
same way on its entry bar, using the last CLOSED higher-timeframe bar (no peeking inside it).
Exits untouched. Pairs, fixed before the run (15m data only covers 25 coins from Feb 2025, so the
lowest pair is 1h):
  1h  entries, 4h  filter (4x)
  4h  entries, 1d  filter (6x)
  12h entries, 3d  filter (6x)
A filter counts only if it beats the same system unfiltered in BOTH halves and its excess over random
timing has t > 2.3 (3 cells). Book, control and null as ms_lab. Top 30 coins, 2023-26.
USAGE  python3 -u htf_st.py
"""
import math
import numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, hist_test as HT
import ms_lab as M, ms_exits as X, regime_filter as RF, setup_lab as S

PAIRS = [("1h", "4h"), ("4h", "1D"), ("12h", "3D")]
_CUR = {}


def load(tf):
    out = {}
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, 1)
        d = d[d.index >= M.D0]
        if tf != "1h":
            d = d.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if len(d) > 300:
            out[coin] = d
    return out


def htf_dir(d1h, ltf_index, ltf, htf):
    """Supertrend direction of the last CLOSED htf bar, aligned to each ltf bar's close."""
    hb = d1h.resample(htf).agg({"high": "max", "low": "min", "close": "last"}).dropna()
    st = HT.supertrend_dir(hb.high.to_numpy(float), hb.low.to_numpy(float), hb.close.to_numpy(float))
    known_at = hb.index + pd.Timedelta(htf)                 # value usable from the htf bar's close
    s = pd.Series(st, index=known_at).sort_index()
    ltf_close = ltf_index + pd.Timedelta(ltf)
    return s.reindex(s.index.union(ltf_close)).ffill().reindex(ltf_close).to_numpy()


def build(o, h, l, c):
    p = X.build("E2", o, h, l, c, 10)
    if _CUR.get("htf") is None:
        return p
    hd = _CUR["htf"]
    out = p.copy(); keep = False
    for t in range(len(p)):
        v = p[t]
        if not np.isfinite(v):
            continue
        prev = p[t - 1] if t > 0 and np.isfinite(p[t - 1]) else 0.0
        if v != 0 and v != prev:
            keep = np.isfinite(hd[t]) and hd[t] == v
        if v != 0 and not keep:
            out[t] = 0.0
    return out


def ev(bars, raw1h, ltf, htf, rg):
    M.build = lambda k, h, l, c, n: build(_CUR["o"], h, l, c)
    ss, cc, tr = [], [], 0
    for coin, d in bars.items():
        _CUR["o"] = d["open"].to_numpy(float)
        _CUR["htf"] = htf_dir(raw1h[coin], d.index, ltf, htf) if htf else None
        s, c, t = M.evaluate({coin: d}, "x", 10, rg)
        ss.append(s.rename(coin)); cc.append(c.rename(coin)); tr += t
    return pd.concat(ss, axis=1).mean(axis=1), pd.concat(cc, axis=1).mean(axis=1), tr


def main():
    rg = np.random.default_rng(46)
    sr = lambda y: y.mean() / y.std() * math.sqrt(365)
    raw = load("1h")
    for ltf, htf in PAIRS:
        bars = raw if ltf == "1h" else load(ltf)
        print(f"\n== {ltf} entries, {htf} Supertrend filter ==")
        s0, c0, t0 = ev(bars, raw, ltf, None, rg); M.report(f"{ltf} unfiltered", s0, c0, t0, tmin=99)
        s1, c1, t1 = ev(bars, raw, ltf, htf, rg); M.report(f"{ltf} + {htf} direction", s1, c1, t1, tmin=2.3)
        mid = s0.index[len(s0) // 2]
        b1 = sr(s1[s1.index < mid]) - sr(s0[s0.index < mid]); b2 = sr(s1[s1.index >= mid]) - sr(s0[s0.index >= mid])
        print(f"      vs unfiltered: Sharpe {sr(s1) - sr(s0):+.2f} (halves {b1:+.2f} / {b2:+.2f})"
              f"  -> {'better in both halves' if b1 > 0 and b2 > 0 else 'not better in both halves'}")
    print("\n== null: random-walk 1h bars, 4h entries with 1d filter ==")
    for seed in (1, 2):
        fake1h = S.fake_world(raw, seed)
        f4 = {k: v.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna() for k, v in fake1h.items()}
        M.report(f"fake{seed} 4h unfiltered", *ev(f4, fake1h, "4h", None, rg), tmin=99)
        M.report(f"fake{seed} 4h + 1D", *ev(f4, fake1h, "4h", "1D", rg), tmin=99)


if __name__ == "__main__":
    main()
