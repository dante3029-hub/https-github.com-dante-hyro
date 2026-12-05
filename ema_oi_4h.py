#!/usr/bin/env python3
"""ema_oi_4h.py -- price coiling around the EMAs while OI rises -> long, 4h, majors (6 Dec 2026). Fixed before running.
  coil     the last 6 closed 4h candles (to t) all close within 1 x ATR14 of EMA50, and |EMA20 - EMA50| <= 0.5 x ATR14 at t
  OI       open interest at the close of t > OI at the close of t-6 (rising over the coil)
  trade    long at the open of t+1; stop = lowest low of the 6 coil candles; stop closer than 0.5 ATR skipped;
           one signal per coil (no new signal until a candle closes outside the coil)
  exits    "2R" and "trail" (setup_lab.py); one trade per coin; control 20 random bars, same stop %, same exit
  universe 13 majors with OI here (ETH BNB XRP SOL ADA DOGE TRX LINK AVAX DOT LTC BCH XLM), 2023-26
  verdict  5th OI idea -> raised bar: monthly t > 2.5, both halves > 0, average R > 0 (then the server window)"""
import sys, math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import event_audit as EA, setup_lab as S, ict_smt_wide as W
MAJORS = "ETH BNB XRP SOL ADA DOGE TRX LINK AVAX DOT LTC BCH XLM".split()
def make_cands(oi):
    def cands(o, h, l, c):
        n = len(c); A = S.atr14(h, l, c)
        e20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy(); e50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
        out = []; in_coil = False
        for t in range(60, n - 1):
            w = slice(t - 5, t + 1)
            coil = np.all(np.abs(c[w] - e50[w]) <= A[t]) and abs(e20[t] - e50[t]) <= 0.5 * A[t]
            if not coil: in_coil = False; continue
            if in_coil: continue
            if np.isfinite(oi[t]) and np.isfinite(oi[t - 6]) and oi[t] > oi[t - 6]:
                out.append((t + 1, 1, np.min(l[w]))); in_coil = True
        return out
    return cands
def load(fake_seed=None):
    bars, ois = {}, {}
    for c in MAJORS:
        o = pd.read_csv(f"oi_data/{c}_oi_1h.csv"); o.index = pd.to_datetime(o.timestamp, unit="ms")
        d = EA.load_bars(c, 4)[["open", "high", "low", "close"]]
        bars[c] = d; ois[c] = o.open_interest.resample("4h").last().reindex(d.index).to_numpy(float)
    if fake_seed is not None:
        bars = S.fake_world(bars, fake_seed)
    return bars, ois
def run(bars, ois, ex, rg, n_ctrl=20):
    frames = []
    for c, d in bars.items():
        df, *_ = S.evaluate({c: d}, make_cands(ois[c]), ex, rg, n_ctrl=n_ctrl, min_stop_atr=0.5)
        if len(df): frames.append(df.assign(coin=c))
    return W.pool(frames)
if __name__ == "__main__":
    if "--null" in sys.argv:
        print("\n  FAKE-PRICE CHECK: real OI, fake prices (must show |t| < 2)\n")
        for w in range(3):
            bars, ois = load(fake_seed=60 + w)
            for ex in ("2R", "trail"):
                df, t, *_ = run(bars, ois, ex, np.random.default_rng(w), n_ctrl=10)
                print(f"  fake {w+1} {ex:<5} {len(df):5d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    bars, ois = load(); rg = np.random.default_rng(20261207)
    print(f"\n  Coil around EMAs + rising OI -> long, 4h, {len(bars)} majors, 2023-26\n")
    for ex in ("2R", "trail"):
        print(S.line(f"exit {ex}", *run(bars, ois, ex, rg), tmin=2.5))
