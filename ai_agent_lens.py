#!/usr/bin/env python3
"""ai_agent_lens.py -- backtest of the 'AI Agent Lens' indicator's setup rule (github.com/roan-maverick/
tradingview-indicator-for-ai-agents, docs/SPECIFICATION.md v1.0). Our own port of the published rules; none of
their code is run. Fixed before running (5 Dec 2026).
  scores   long/short 0-100 exactly as spec section 5 (EMA 20/50/200, RSI 14 with 75/25, MACD 12/26/9 histogram,
           DMI/ADX 14, volume vs 20-bar average, HTF close[1] vs HTF EMA50[1])
  regime   spec section 4 (ATR percentile >= 90 -> HIGH_VOL; EMA200 slope over 5 bars, ADX >= 20)
  setup    score crosses up through 70; LONG not in TREND_DOWN, SHORT not in TREND_UP, none in HIGH_VOL; both -> none
  trade    stop = signal close -/+ 1.5 ATR; entry at the next open (setup_lab, one trade per coin)
  exits    "own": their tracker (3R target or stop, stop first, no time limit); "2R"; "trail"
  bars     1h with a 4h HTF (their default); 4h with a daily HTF (their advice). 6 cells -> t > 2.5, halves > 0, avg > 0"""
import sys, math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import event_audit as EA, short_risk as SR, fvg_revisit as FV, setup_lab as S, ict_smt_wide as W
def rma(x, n): return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()
def own(o, h, l, c, atr, i, side, stop):
    e = o[i]; risk = (e - stop) * side
    if not (np.isfinite(e) and risk > 0): return None
    tgt = e + side * 3 * risk
    for j in range(i, len(c)):
        if (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop): return -1.0 - S.RT * e / risk, j
        if (side > 0 and h[j] >= tgt) or (side < 0 and l[j] <= tgt): return 3.0 - S.RT * e / risk, j
    return side * (c[-1] - e) / risk - S.RT * e / risk, len(c) - 1
S.EXITS["own"] = own
def make_cands(d, htf):
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    def cands(*_):
        n = len(c); pc = np.r_[np.nan, c[:-1]]
        tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc))); atr = rma(tr, 14)
        e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
        dc = np.diff(c, prepend=np.nan); rs = rma(np.where(dc > 0, dc, 0.0), 14) / rma(np.where(dc < 0, -dc, 0.0), 14); rsi = 100 - 100 / (1 + rs)
        macd = ema(c, 12) - ema(c, 26); hist = macd - ema(macd, 9); hist_up = hist > np.r_[np.nan, hist[:-1]]
        up = h - np.r_[np.nan, h[:-1]]; dn = np.r_[np.nan, l[:-1]] - l
        pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
        str_ = rma(tr, 14); dip = 100 * rma(pdm, 14) / str_; dim = 100 * rma(mdm, 14) / str_
        adx = rma(100 * abs(dip - dim) / np.where(dip + dim > 0, dip + dim, np.nan), 14)
        apct = pd.Series(atr).rolling(101).apply(lambda w: (w[:-1] <= w[-1]).mean() * 100, raw=True).to_numpy()
        rvol = v / pd.Series(v).rolling(20).mean().to_numpy()
        H = d.close.resample(htf).last().dropna(); He = pd.Series(ema(H.to_numpy(), 50), index=H.index)
        prev_c, prev_e = H.shift(1), He.shift(1)                        # last COMPLETED higher-timeframe bar
        bucket = d.index.floor(htf); hb = np.sign((prev_c - prev_e).reindex(bucket).to_numpy())
        slope_up = e200 > np.r_[np.full(5, np.nan), e200[:-5]]; slope_dn = e200 < np.r_[np.full(5, np.nan), e200[:-5]]
        reg = np.where(apct >= 90, 3, np.where((c > e200) & slope_up & (adx >= 20), 1, np.where((c < e200) & slope_dn & (adx >= 20), -1, 0)))
        bull, bear = c > o, c < o
        def vol_pts(b): return np.where(b & (rvol >= 1.5), 20, np.where(b & (rvol >= 1.0), 12, np.where(b, 6, 0)))
        L = (7 * (e20 > e50) + 7 * (e50 > e200) + 6 * (c > e20) + np.where(rsi > 50, np.where(rsi >= 75, 4, 10), 0)
             + 5 * (hist > 0) + 5 * hist_up + 10 * (dip > dim) + 10 * ((dip > dim) & (adx >= 20)) + vol_pts(bull)
             + np.where(hb > 0, 20, np.where(hb < 0, 0, 10)))
        Sc = (7 * (e20 < e50) + 7 * (e50 < e200) + 6 * (c < e20) + np.where(rsi < 50, np.where(rsi <= 25, 4, 10), 0)
              + 5 * (hist < 0) + 5 * (~hist_up & np.isfinite(hist)) + 10 * (dim > dip) + 10 * ((dim > dip) & (adx >= 20)) + vol_pts(bear)
              + np.where(hb < 0, 20, np.where(hb > 0, 0, 10)))
        out = []
        for t in range(220, n - 1):
            lo = L[t] >= 70 and L[t - 1] < 70 and reg[t] not in (-1, 3)
            so = Sc[t] >= 70 and Sc[t - 1] < 70 and reg[t] not in (1, 3)
            if lo and so or not np.isfinite(atr[t]): continue
            if lo: out.append((t + 1, 1, c[t] - 1.5 * atr[t]))
            elif so: out.append((t + 1, -1, c[t] + 1.5 * atr[t]))
        return out
    return cands
def run(bars, htf, ex, rg, n_ctrl=20):
    frames = []
    for coin, d in bars.items():
        df, *_ = S.evaluate({coin: d[["open", "high", "low", "close"]]}, make_cands(d, htf), ex, rg, n_ctrl=n_ctrl)
        if len(df): frames.append(df.assign(coin=coin))
    return W.pool(frames)
if __name__ == "__main__":
    coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30); CFG = ((1, "4h"), (4, "1D"))
    sets = {}
    for tf, htf in CFG:
        b = {c: EA.load_bars(c, tf) for c in coins}; sets[tf] = {k: v for k, v in b.items() if v is not None and len(v) > 500}
    if "--null" in sys.argv:
        print("\n  RANDOM-WALK NULL (must show |t| < 2)\n")
        for tf, htf in CFG:
            fw = S.fake_world(sets[tf], 800 + tf)
            for k in fw: fw[k]["volume"] = sets[tf][k]["volume"].to_numpy()
            for ex in ("own", "2R", "trail"):
                df, t, *_ = run(fw, htf, ex, np.random.default_rng(tf), n_ctrl=10)
                print(f"  {tf}h {ex:<6} {len(df):6d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261220)
    print("\n  AI Agent Lens setup rule (score crosses 70) -- top 30, 2023-26\n")
    for tf, htf in CFG:
        for ex in ("own", "2R", "trail"):
            print(S.line(f"{tf}h (HTF {htf})  {ex}", *run(sets[tf], htf, ex, rg), tmin=2.5))
