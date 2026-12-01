#!/usr/bin/env python3
"""breaks_chand.py -- FINAL variant of the ChartPrime daily breakout, fixed before running.
  entry  Break Res long when SMA10 > SMA40 at the signal bar; Break Sup short when SMA10 < SMA40
         (levels/signals exactly as hist_breaks.signals)
  exit   3 x ATR14 chandelier on daily closes: exit at the next open after a close more than
         3 ATR below the highest close since entry (longs) / above the lowest close (shorts)
  costs  0.17% round trip; control random entries, same coin, side and holding length
  verdict avg > random, monthly t > 2, both halves > 0
  python3 breaks_chand.py          -> 2023-26 on the repo data (here)
  python3 breaks_chand.py --hist   -> Binance 2020-23 on the server (needs hist_test.py, hist_breaks.py)"""
import sys, zlib, math, numpy as np, pandas as pd
import hist_breaks as HB
RT = 0.0017
def trades(o, h, l, c, v):
    s10, s40 = pd.Series(c).rolling(10).mean().to_numpy(), pd.Series(c).rolling(40).mean().to_numpy()
    trend = np.sign(s10 - s40)
    pc = np.r_[np.nan, c[:-1]]; tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, ignore_na=True).mean().to_numpy()
    sig = [(eb, s) for eb, s in sorted(HB.signals(o, h, l, c, v)) if np.isfinite(trend[eb - 1]) and trend[eb - 1] == s]
    out, busy = [], -1
    for eb, side in sig:
        if eb <= busy or eb >= len(c) - 1 or not np.isfinite(o[eb]): continue
        ext, ex = c[eb], None
        for t in range(eb, len(c) - 1):
            if not (np.isfinite(c[t]) and np.isfinite(atr[t])): continue
            ext = max(ext, c[t]) if side > 0 else min(ext, c[t])
            if (side > 0 and c[t] < ext - 3 * atr[t]) or (side < 0 and c[t] > ext + 3 * atr[t]):
                ex = t + 1; break
        if ex is None: ex = len(c) - 1
        while ex > eb and not np.isfinite(o[ex]) and not np.isfinite(c[ex]): ex -= 1
        px = o[ex] if np.isfinite(o[ex]) and ex < len(c) - 1 else c[ex]
        if ex > eb and np.isfinite(px): out.append((eb, ex, side, side * (px / o[eb] - 1) - RT))
        busy = ex
    return out
def evaluate(rows, pool, dates_split, label):
    df = pd.DataFrame(rows, columns=["ts", "coin", "side", "eb", "ex", "r"]).sort_values("ts")
    rg = np.random.default_rng(zlib.crc32(label.encode())); ctrl = []
    for _ in range(40):
        acc = []
        for coin, side, eb, ex in zip(df.coin, df.side, df.eb, df.ex):
            o, c = pool[coin]; hgt = ex - eb; ok = np.flatnonzero(np.isfinite(o))
            ok = ok[(ok > 60) & (ok < len(o) - hgt - 1)]
            if len(ok) == 0: continue
            s = int(rg.choice(ok))
            if np.isfinite(o[s + hgt]): acc.append(side * (o[s + hgt] / o[s] - 1) - RT)
        ctrl.append(np.mean(acc))
    cm = np.mean(ctrl); mon = df.groupby(df.ts.dt.to_period("M")).r.mean(); t = mon.mean() / (mon.std(ddof=1) / math.sqrt(len(mon)))
    split = dates_split if dates_split is not None else df.ts.iloc[len(df) // 2]
    h1, h2 = df.r[df.ts < split].mean(), df.r[df.ts >= split].mean(); top = df.nlargest(10, "r")
    print(f"\n  {label}\n")
    for s, lab in ((1, "Break Res long"), (-1, "Break Sup short")):
        x = df[df.side == s]; print(f"  {lab:<16} {len(x):4d} trades  win {(x.r>0).mean()*100:3.0f}%  avg {x.r.mean()*100:+.2f}%  median {x.r.median()*100:+.2f}%  avg hold {(x.ex-x.eb).mean():.1f} days")
    print(f"  both: {len(df)} trades  avg {df.r.mean()*100:+.2f}%  random {cm*100:+.2f}%  monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)})"
          f"  halves {h1*100:+.2f}% / {h2*100:+.2f}%  without 10 best {df.drop(top.index).r.mean()*100:+.2f}%  worst {df.r.min()*100:+.0f}%")
    print("  by year: " + "  ".join(f"{y}: {g.r.mean()*100:+.1f}% ({len(g)})" for y, g in df.groupby(df.ts.dt.year)))
    ok = df.r.mean() > cm and t > 2 and h1 > 0 and h2 > 0; print(f"  verdict: {'PASS' if ok else 'REJECT'}")
def main():
    rows, pool = [], {}
    if "--hist" in sys.argv:
        import hist_test as HT
        px, fn = HT.download(); P = HT.panels(px, fn); dates = P["dates"]
        for j, coin in enumerate(P["coins"]):
            o, h, l, c, v = P["O"][:, j], P["H"][:, j], P["L"][:, j], P["PX"][:, j], P["QV"][:, j]
            for eb, ex, side, r in trades(o, h, l, c, v): rows.append((dates[eb], coin, side, eb, ex, r))
            pool[coin] = (o, c)
        evaluate(rows, pool, HT.SPLIT, f"Breakout + trend filter + 3xATR chandelier, Binance {dates[0].date()} -> {dates[-1].date()}")
    else:
        import event_audit as EA, short_risk as SR, fvg_revisit as FV
        for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
            d = EA.load_bars(coin, 1).resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
            o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
            for eb, ex, side, r in trades(o, h, l, c, v): rows.append((d.index[eb], coin, side, eb, ex, r))
            pool[coin] = (o, c)
        evaluate(rows, pool, None, "Breakout + trend filter + 3xATR chandelier, top 30, 2023-26")
if __name__ == "__main__":
    main()
