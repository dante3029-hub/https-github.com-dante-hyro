#!/usr/bin/env python3
"""cme_gap.py -- NWOG / CME weekend gap fill (4 Dec 2026). Fixed before running. 1h bars, 2023-26.
  times   Friday close = the 1h bar ending at 16:00 America/Chicago on Friday (its close);
          reopen = the 1h bar starting at 17:00 America/Chicago on Sunday (its open). Daylight saving handled.
  gap     reopen open / Friday close - 1; only |gap| >= 0.5%
  trade   fade toward the Friday close: enter at the reopen bar's open; stop = the gap's size on the other side (1R)
  exits   "fill": target = Friday close (= 1R), 120 bars max, stop wins ties;  "trail": setup_lab trailing exit
  coins   top 30 + BTC (ETH / ETHBTC); control 20 random bars, same coin/side/stop %, same exit
  cells   2 -> t > 2.2, both halves > 0, avg > 0.  Null first (fake prices)."""
import sys, math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import event_audit as EA, short_risk as SR, fvg_revisit as FV, setup_lab as S, ict_smt_wide as W
def fill(o, h, l, c, atr, i, side, stop):
    e = o[i]; risk = (e - stop) * side
    if not (np.isfinite(e) and risk > 0): return None
    tgt = e + side * risk; j1 = min(i + 120, len(c))
    for j in range(i, j1):
        hit_s = (l[j] <= stop) if side > 0 else (h[j] >= stop); hit_t = (h[j] >= tgt) if side > 0 else (l[j] <= tgt)
        if hit_s: return -1.0 - S.RT * e / risk, j
        if hit_t: return 1.0 - S.RT * e / risk, j
    return side * (c[j1 - 1] - e) / risk - S.RT * e / risk, j1 - 1
S.EXITS["fill"] = fill
def make_cands(index):
    ct = index.tz_localize("UTC").tz_convert("America/Chicago")
    fri_end = np.flatnonzero((ct.dayofweek == 4) & (ct.hour == 15))          # bar 15:00-16:00 CT -> its close is the CME close
    sun_open = np.flatnonzero((ct.dayofweek == 6) & (ct.hour == 17))
    def cands(o, h, l, c):
        out = []
        for f in fri_end:
            s = sun_open[(sun_open > f) & (sun_open < f + 60)]
            if not len(s): continue
            i = s[0]; fc = c[f]; g = o[i] / fc - 1
            if not np.isfinite(g) or abs(g) < 0.005: continue
            side = -1 if g > 0 else 1; stop = o[i] + (o[i] - fc)            # gap size on the other side
            out.append((i, side, stop))
        return out
    return cands
def bars_for(coins):
    out = {}
    for c in coins:
        d = EA.load_bars(c, 1)
        if d is not None and len(d) > 1000: out[c] = d[["open", "high", "low", "close"]]
    eth = EA.load_bars("ETH", 1); btc = W.refs()["BTC"].reindex(eth.index)
    k = btc / eth.close                                                       # BTC bars from ETH bars x (BTC/ETH ratio)
    out["BTC"] = pd.DataFrame({"open": eth.open * k.shift(1).bfill(), "high": eth.high * k, "low": eth.low * k, "close": btc}).dropna()
    out["BTC"]["high"] = out["BTC"].max(axis=1); out["BTC"]["low"] = out["BTC"][["open", "high", "low", "close"]].min(axis=1)
    return out
def run(bars, ex, rg, n_ctrl=20):
    frames = []
    for coin, d in bars.items():
        df, *_ = S.evaluate({coin: d}, make_cands(d.index), ex, rg, n_ctrl=n_ctrl)
        if len(df): frames.append(df.assign(coin=coin))
    return W.pool(frames)
if __name__ == "__main__":
    bars = bars_for(FV.top_by_liquidity(SR.universe(), EA.load_bars, 30))
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL (must show |t| < 2)\n")
        for ex in ("fill", "trail"):
            for w in range(2):
                df, t, *_ = run(S.fake_world(bars, 600 + w), ex, np.random.default_rng(w), n_ctrl=10)
                print(f"  {ex:<6} fake {w+1}: {len(df):5d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261218)
    print("\n  CME weekend gap fill (NWOG), top 30 + BTC, 1h, 2023-26\n")
    for ex in ("fill", "trail"):
        df, t, h1, h2, m = run(bars, ex, rg)
        print(S.line(f"exit {ex}", df, t, h1, h2, m, tmin=2.2))
        b = df[df.coin == "BTC"]; print(f"        BTC alone: {len(b)} gaps  avg {b.r.mean():+.3f}R  random {b.ctrl.mean():+.3f}R  win {(b.r>0).mean()*100:.0f}%"
              f"   | gaps filled within 5 days (all coins): {(df.r > 0.5).mean()*100:.0f}%" if ex == "fill" else "")
