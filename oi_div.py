#!/usr/bin/env python3
"""oi_div.py -- OI divergence at daily swing points, majors only (6 Dec 2026). Fixed before running.
  universe  BTC ETH BNB XRP SOL ADA DOGE TRX LINK AVAX DOT LTC BCH ATOM ETC XLM (coins without OI in a window skipped)
  swings    daily highs/lows, 3 bars each side, usable once confirmed (3 days later)
  short     new confirmed swing high p ABOVE the previous swing high q, while daily OI at p < OI at q
            (rally on shorts covering, not new buyers) -> short at the open of p+4; stop = highest high p..p+3
  long      new confirmed swing low p BELOW the previous swing low q, while OI at p < OI at q (longs capitulating)
            -> long at the open of p+4; stop = lowest low p..p+3
  exits     "2R" (2R target, 48 days max, stop first) and "trail" (no target, 3 x ATR14 trailing on closes,
            hit intrabar from the next day); stop closer than 0.5 ATR skipped; 0.17% round trip in R; one trade per coin
  control   20 random days per trade: same coin, side, stop %, same exit
  verdict   2 cells: monthly t > 2.2, both halves > 0, average R > 0 -- on 2023-26 AND on Dec 2021 - Jan 2023
  python3 oi_div.py   (2023-26 here)   |   python3 oi_div.py --hist   (server: needs hist_test.py + hist_oi.py, cached OI)"""
import sys, math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
MAJORS = "BTC ETH BNB XRP SOL ADA DOGE TRX LINK AVAX DOT LTC BCH ATOM ETC XLM".split()
RT, K = 0.0017, 3
def atr14(h, l, c):
    pc = np.r_[np.nan, c[:-1]]
    return pd.Series(np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))).ewm(alpha=1/14, adjust=False).mean().to_numpy()
def two_r(o, h, l, c, A, i, side, stop):
    e = o[i]; risk = (e - stop) * side
    if not (np.isfinite(e) and risk > 0): return None
    tgt = e + side * 2 * risk; j1 = min(i + 48, len(c))
    for j in range(i, j1):
        if (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop): return -1.0 - RT * e / risk, j
        if (side > 0 and h[j] >= tgt) or (side < 0 and l[j] <= tgt): return 2.0 - RT * e / risk, j
    return side * (c[j1 - 1] - e) / risk - RT * e / risk, j1 - 1
def trail(o, h, l, c, A, i, side, stop):
    e = o[i]; risk = (e - stop) * side
    if not (np.isfinite(e) and risk > 0): return None
    tr, best = stop, None
    for j in range(i, len(c)):
        if j == i:
            if (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop): return -1.0 - RT * e / risk, j
        elif (side > 0 and l[j] <= tr) or (side < 0 and h[j] >= tr):
            px = min(tr, o[j]) if side > 0 else max(tr, o[j]); return side * (px - e) / risk - RT * e / risk, j
        if not np.isfinite(c[j]): continue
        best = c[j] if best is None else (max(best, c[j]) if side > 0 else min(best, c[j]))
        if np.isfinite(A[j]):
            cand = best - side * 3 * A[j]; tr = max(tr, cand) if side > 0 else min(tr, cand)
    return side * (c[-1] - e) / risk - RT * e / risk, len(c) - 1
EX = {"2R": two_r, "trail": trail}
def cands(o, h, l, c, oi):
    n = len(c); out = []
    for side, x, sgn in ((-1, h, 1), (1, l, -1)):
        y = sgn * x
        P = [i for i in range(K, n - K) if np.isfinite(y[i]) and y[i] == np.nanmax(y[i - K:i + K + 1])]
        for q, p in zip(P, P[1:]):
            e = p + K + 1
            if e >= n - 1 or not (np.isfinite(oi[p]) and np.isfinite(oi[q])): continue
            if y[p] > y[q] and oi[p] < oi[q]:
                stop = np.nanmax(h[p:p + K + 1]) if side < 0 else np.nanmin(l[p:p + K + 1])
                out.append((e, side, stop))
    return sorted(out)
def evaluate(frames, rg):
    res = {}
    for ex in ("2R", "trail"):
        rows = []
        for coin, (d, oi) in frames.items():
            o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); n = len(c); A = atr14(h, l, c); busy = -1
            for i, side, stop in cands(o, h, l, c, oi):
                if i <= busy or not np.isfinite(o[i]) or (o[i] - stop) * side <= 0 or abs(o[i] - stop) < 0.5 * A[i - 1]: continue
                r = EX[ex](o, h, l, c, A, i, side, stop)
                if r is None: continue
                busy = r[1]; pct = abs(o[i] - stop) / o[i]; ctl = []
                for s in rg.integers(20, n - 5, 20):
                    cr = EX[ex](o, h, l, c, A, s, side, o[s] * (1 - side * pct))
                    if cr is not None: ctl.append(cr[0])
                rows.append((d.index[i], coin, side, r[0], np.mean(ctl)))
        df = pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl"]).sort_values("ts"); df["x"] = df.r - df.ctrl
        m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 2 else np.nan
        mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
        ok = t > 2.2 and h1 > 0 and h2 > 0 and df.r.mean() > 0
        print(f"  exit {ex:<5} {len(df):4d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R"
              f"  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  {'PASS' if ok else 'REJECT'}")
        for s, nm in ((-1, "bearish div -> short"), (1, "bullish div -> long")):
            x = df[df.side == s]; print(f"        {nm:<22}{len(x):4d}  avg {x.r.mean():+.3f}R  random {x.ctrl.mean():+.3f}R")
def main():
    rg = np.random.default_rng(20261206); frames = {}
    if "--hist" in sys.argv:
        import hist_test as HT, hist_oi as HO
        px, fn = HT.download(); P = HT.panels(px, fn); coins = [c for c in MAJORS if c in P["coins"]]
        oi = HO.download_oi(coins); dates = P["dates"]
        win = (dates >= pd.Timestamp(HO.D0) - pd.Timedelta(days=30)) & (dates <= pd.Timestamp(HO.D1))
        for c in coins:
            j = P["coins"].index(c); s = oi.get(c)
            if s is None or s.notna().sum() < 60: print(f"  skip {c}: no OI"); continue
            d = pd.DataFrame({"open": P["O"][:, j], "high": P["H"][:, j], "low": P["L"][:, j], "close": P["PX"][:, j]}, index=dates)[win]
            frames[c] = (d, s.reindex(d.index).to_numpy(float))
        label = "Binance OI Dec 2021 - Jan 2023"
    else:
        import event_audit as EA
        for c in MAJORS:
            try:
                o = pd.read_csv(f"oi_data/{c}_oi_1h.csv"); o.index = pd.to_datetime(o.timestamp, unit="ms")
            except FileNotFoundError:
                print(f"  skip {c}: no OI here"); continue
            d = EA.load_bars(c, 1).resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            frames[c] = (d, o.open_interest.resample("1D").last().reindex(d.index).to_numpy(float))
        label = "2023-26"
    print(f"\n  OI divergence at daily swings, majors ({len(frames)} coins), {label}\n")
    evaluate(frames, rg)
if __name__ == "__main__":
    main()
