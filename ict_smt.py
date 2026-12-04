#!/usr/bin/env python3
"""ict_smt.py -- ICT SMT divergence, BTC vs ETH (4 Dec 2026). Fixed before running.
  data    ETH bars (1h -> 1h/4h/12h); BTC close = ETH close / ETHBTC close, same timestamps
  swings  pivots on CLOSES, 3 bars each side, confirmed 3 bars later, in each series
  bullish when a new pivot low p is confirmed in coin A and it is LOWER than A's previous pivot low q, while coin B's
          lowest close in the same windows (p-3..p+3 vs q-3..q+3) is HIGHER (either coin can be A).
          -> long ETH at the open after confirmation (p+4), stop = ETH's lowest low in p-3..p+3
  bearish mirror on pivot highs -> short ETH, stop = ETH's highest high in the window
  exits   "2R" and "trail" (setup_lab.py), min stop 0.5 ATR. 6 cells -> t > 2.5, halves > 0, avg > 0. Null first."""
import sys, numpy as np, pandas as pd
import event_audit as EA, setup_lab as S
K = 3
def piv(x, sign):
    n = len(x); y = sign * x
    return [i for i in range(K, n - K) if np.isfinite(y[i]) and y[i] == np.nanmax(y[i - K:i + K + 1])]
def make_cands(btc):
    def cands(o, h, l, c):
        n = len(c); out = []; seen = set()
        for sign, side in ((-1, 1), (1, -1)):                  # sign -1: lows (bullish), +1: highs (bearish)
            for A, B in ((c, btc), (btc, c)):
                P = piv(A, sign)
                for q, p in zip(P, P[1:]):
                    ext = lambda x, i: (np.nanmin if sign < 0 else np.nanmax)(x[i - K:i + K + 1])
                    a_lower = A[p] < A[q] if sign < 0 else A[p] > A[q]
                    b_holds = ext(B, p) > ext(B, q) if sign < 0 else ext(B, p) < ext(B, q)
                    e = p + K + 1
                    if a_lower and b_holds and e < n - 1 and e not in seen:
                        seen.add(e); stop = np.min(l[p - K:p + K + 1]) if side > 0 else np.max(h[p - K:p + K + 1])
                        out.append((e, side, stop))
        return out
    return cands
def load(tf):
    eth = EA.load_bars("ETH", 1)
    eb = pd.read_csv("btc_pairs/ETHBTC_1h.csv", usecols=["open_time", "close"]); eb.index = pd.to_datetime(eb.open_time, unit="ms")
    btc_c = (eth.close / eb.close.astype(float).reindex(eth.index)).rename("btc")
    d = eth.copy(); d["btc"] = btc_c
    if tf > 1:
        d = d.resample(f"{tf}h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "btc": "last"}).dropna()
    return d.dropna(subset=["open", "close"])
def run(d, ex, rg, n_ctrl=20):
    import math
    df, t, h1, h2, m = S.evaluate({"ETH": d[["open", "high", "low", "close"]]}, make_cands(d.btc.to_numpy(float)), ex, rg, n_ctrl=n_ctrl, min_stop_atr=0.5)
    return df, t, h1, h2, m
if __name__ == "__main__":
    TFS = (1, 4, 12); data = {tf: load(tf) for tf in TFS}
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL: fake ETH and a fake BTC correlated 0.8 with it (must show |t| < 2)\n")
        for tf in TFS:
            for ex in ("2R", "trail"):
                ts = []
                for w in range(3):
                    g = np.random.default_rng(300 + 10 * tf + w); d = data[tf]; n = len(d); sig = np.log(d.close).diff().std()
                    z1, z2 = g.normal(0, 1, (2, n * 12 + 1)); zb = 0.8 * z1 + 0.6 * z2
                    tick = 100 * np.exp(np.cumsum(z1 * sig / np.sqrt(12))); tb = 100 * np.exp(np.cumsum(zb * sig / np.sqrt(12)))
                    seg = np.lib.stride_tricks.sliding_window_view(tick, 13)[::12][:n]
                    f = pd.DataFrame({"open": seg[:, 0], "high": seg.max(axis=1), "low": seg.min(axis=1), "close": seg[:, -1],
                                      "btc": tb[12::12][:n]}, index=d.index)
                    df, t, *_ = run(f, ex, np.random.default_rng(w), n_ctrl=10); ts.append(t)
                print(f"  {tf:>2}h {ex:<6} t on 3 fake worlds: " + "  ".join(f"{x:+.2f}" for x in ts) + f"   {'OK' if max(map(abs, ts)) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261215)
    print("\n  ICT SMT divergence, BTC vs ETH, trading ETH -- 2023-26\n")
    for tf in TFS:
        for ex in ("2R", "trail"):
            print(S.line(f"{tf:>2}h  exit {ex}", *run(data[tf], ex, rg), tmin=2.5))
