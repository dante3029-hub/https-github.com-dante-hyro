#!/usr/bin/env python3
"""ict_smt_wide.py -- SMT divergence on many pairs (4 Dec 2026). Fixed before running.
  rule     exactly ict_smt.py (close pivots, 3 bars, lower low vs higher low / higher high vs lower high,
           entry at the open after confirmation, stop at the traded coin's extreme around the pivot)
  pairs    each top-30 coin X (ETH excluded as X) against ETH, and against BTC (ETH close / ETHBTC close); trade X
  bars     1h only (where ict_smt.py showed the effect), 2023-26
  exits    "2R" and "trail", min stop 0.5 ATR. 4 cells (2 references x 2 exits) -> t > 2.4, halves > 0, avg > 0
  null     fake X correlated 0.8 with a fake reference, same pipeline: |t| < 2 required"""
import sys, math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, setup_lab as S, ict_smt as M
def refs():
    eth = EA.load_bars("ETH", 1)
    eb = pd.read_csv("btc_pairs/ETHBTC_1h.csv", usecols=["open_time", "close"]); eb.index = pd.to_datetime(eb.open_time, unit="ms")
    return {"ETH": eth.close, "BTC": eth.close / eb.close.astype(float).reindex(eth.index)}
def pool(frames):
    df = pd.concat(frames).sort_values("ts")
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]
    return df, t, df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean(), m
def run(coins, R, ex, rg, n_ctrl=20, fake=None):
    frames = []
    for coin in coins:
        d = fake[coin][0] if fake else EA.load_bars(coin, 1)
        if d is None or len(d) < 1000: continue
        ref = (fake[coin][1] if fake else R.reindex(d.index)).to_numpy(float)
        if np.isfinite(ref).sum() < 1000: continue
        df, *_ = S.evaluate({coin: d[["open", "high", "low", "close"]]}, M.make_cands(ref), ex, rg, n_ctrl=n_ctrl, min_stop_atr=0.5)
        if len(df): df["coin"] = coin; frames.append(df)
    return pool(frames)
if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    coins = [c for c in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30) if c != "ETH"]; RF = refs()
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL: each fake coin correlated 0.8 with a fake reference (must show |t| < 2)\n")
        for ex in ("2R", "trail"):
            for w in range(2):
                g = np.random.default_rng(500 + w); fake = {}
                for coin in coins:
                    d = EA.load_bars(coin, 1)
                    if d is None or len(d) < 1000: continue
                    n = len(d); sig = np.log(d.close).diff().std(); z1, z2 = g.normal(0, 1, (2, n * 12 + 1))
                    tx = 100 * np.exp(np.cumsum(z1 * sig / math.sqrt(12))); tr = 100 * np.exp(np.cumsum((0.8 * z1 + 0.6 * z2) * sig / math.sqrt(12)))
                    seg = np.lib.stride_tricks.sliding_window_view(tx, 13)[::12][:n]
                    fake[coin] = (pd.DataFrame({"open": seg[:, 0], "high": seg.max(axis=1), "low": seg.min(axis=1), "close": seg[:, -1]}, index=d.index),
                                  pd.Series(tr[12::12][:n], index=d.index))
                df, t, *_ = run(list(fake), None, ex, np.random.default_rng(w), n_ctrl=10, fake=fake)
                print(f"  {ex:<6} fake {w+1}: {len(df):6d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261216)
    print(f"\n  SMT divergence, {len(coins)} coins vs ETH and vs BTC, 1h, 2023-26\n")
    for name, R in RF.items():
        for ex in ("2R", "trail"):
            df, t, h1, h2, m = run(coins, R, ex, rg)
            print(S.line(f"vs {name}  exit {ex}", df, t, h1, h2, m, tmin=2.4))
            by = df.groupby("coin").x.mean(); print(f"        coins beating random: {(by > 0).sum()}/{len(by)}   by year: "
                  + "  ".join(f"{y}: {g.r.mean():+.3f}R" for y, g in df.groupby(df.ts.dt.year)))
