#!/usr/bin/env python3
"""ict_smt_fees.py -- SMT divergence with realistic split fees + two pre-registered filters (4 Dec 2026).
  rule    exactly ict_smt_wide.py (29 coins x ETH and BTC references, 1h, close pivots, 2023-26)
  fees    entry = limit at the bar's open: maker 0.015%; filled only if price trades >= 0.02% through it within the
          bar (else the trade is MISSED); exit = taker 0.045% + 0.03% slippage. Round trip 0.09%. Random entries pay
          the same 0.09% (they are not subject to the missed-fill rule -- this favours the control, not us).
  filters (fixed before running)  F1 TREND: only SMT trades in the direction of the daily Supertrend(10,3)+structure
          filter (previous daily close).  F2 DOUBLE: only when the coin diverges from BOTH ETH and BTC with the same
          entry bar and side.
  cells   base x 2 refs x 2 exits (4) + F1 x 2 refs x 2 exits (4) + F2 x 2 exits (2) = 10 -> t > 2.6, halves > 0, avg > 0"""
import math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import event_audit as EA, short_risk as SR, fvg_revisit as FV, setup_lab as S, ict_eqhl as Q, ict_smt as M, ict_smt_wide as W, ict_htf_align as A
S.RT = Q.RT = 0.0009
def filled(o, h, l, cands):
    return [(i, s, st) for i, s, st in cands if i < len(o) and np.isfinite(o[i]) and
            ((s > 0 and l[i] <= o[i] * (1 - 0.0002)) or (s < 0 and h[i] >= o[i] * (1 + 0.0002)))]
def run(coins, RF, which, ex, rg, filt=None):
    frames = []
    for coin in coins:
        d = EA.load_bars(coin, 1)
        if d is None or len(d) < 1000: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        F = A.hourly_filter(d) if filt == "trend" else None
        sets = {nm: M.make_cands(RF[nm].reindex(d.index).to_numpy(float))(o, h, l, c) for nm in RF}
        if which == "both":
            b = {(i, s) for i, s, _ in sets["BTC"]}
            cand = [(i, s, st) for i, s, st in sets["ETH"] if (i, s) in b]
        else:
            cand = sets[which]
        if F is not None: cand = [x for x in cand if F[x[0]] == x[1]]
        cand = filled(o, h, l, cand)
        df, *_ = S.evaluate({coin: d[["open", "high", "low", "close"]]}, lambda *a, cc=cand: cc, ex, rg, min_stop_atr=0.5)
        if len(df): frames.append(df.assign(coin=coin))
    return W.pool(frames)
if __name__ == "__main__":
    coins = [c for c in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30) if c != "ETH"]; RF = W.refs()
    rg = np.random.default_rng(20261217); T = 2.6
    print("\n  SMT divergence, 29 coins, 1h, 2023-26 -- split fees (maker entry, taker exit: 0.09% round trip)\n")
    for lab, which, filt in (("vs ETH", "ETH", None), ("vs BTC", "BTC", None), ("vs ETH + trend", "ETH", "trend"),
                             ("vs BTC + trend", "BTC", "trend"), ("DOUBLE (ETH and BTC)", "both", None)):
        for ex in ("2R", "trail"):
            df, t, h1, h2, m = run(coins, RF, which, ex, rg, filt)
            print(S.line(f"{lab:<20} {ex}", df, t, h1, h2, m, tmin=T))
            print("        by year: " + "  ".join(f"{y}: {g.r.mean():+.3f}R" for y, g in df.groupby(df.ts.dt.year))
                  + f"   coins beating random {(df.groupby('coin').x.mean() > 0).sum()}/{df.coin.nunique()}")
