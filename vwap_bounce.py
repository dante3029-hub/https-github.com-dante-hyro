#!/usr/bin/env python3
"""vwap_bounce.py -- extension away from session VWAP, retest, VWAP holds. Pre-registered, one run.
  session   UTC day; VWAP and volume-weighted SD bands reset at 00:00; no signals in the first 2h
  extension a close >= VWAP + 2 SD (long setup) / <= VWAP - 2 SD (short setup) arms that side
  retest    later the same session: low <= VWAP and close > VWAP (long) / high >= VWAP and close < VWAP
            (short); VWAP here = the bar's own running VWAP, known at its close -> enter next open
  stop      retest bar's low (long) / high (short)
  target    the session extreme reached since arming (the measured move back to the high/low)
  exit      stop / target / last bar of the session; stop+target same bar = stop; gap fills at open
  rules     one trade per side per session; target must be beyond entry; 1R > 0.51%; 0.17% round trip
  control   random bars in the same session hours, same coin and side, same stop % and target %
  verdict   avg R > 0, beats random, monthly t > 2, both halves > 0
  cells     15m (25 coins, Feb 2025 - Aug 2026) and 1h (63 coins, Feb 2023 - Sep 2026)"""
import zlib, numpy as np, pandas as pd
import vwap_accept as VA, of_flow as OF, event_audit as EA, short_risk as SR
RT = 0.0017
def trade(o, h, l, c, day, eb, side, stop, tgt):
    ent = o[eb]; j = eb
    while j < len(c) and day[j] == day[eb]:
        if (l[j] <= stop) if side > 0 else (h[j] >= stop):
            px = stop if j == eb else (min(stop, o[j]) if side > 0 else max(stop, o[j])); return side * (px - ent)
        if (h[j] >= tgt) if side > 0 else (l[j] <= tgt):
            px = tgt if j == eb else (max(tgt, o[j]) if side > 0 else min(tgt, o[j])); return side * (px - ent)
        j += 1
    return side * (c[j - 1] - ent)
def run(coins, loader, tf, bar_h, rg):
    rows, pool = [], {}
    for coin in coins:
        d = loader(coin, tf)
        if d is None or len(d) < 500: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        vw, sd, day, hour = VA.sessions(d)
        n = len(c); armed = {1: None, -1: None}; ext = {1: -np.inf, -1: np.inf}; done = set()
        for i in range(1, n - 1):
            if day[i] != day[i - 1]:
                armed = {1: None, -1: None}; ext = {1: -np.inf, -1: np.inf}
            if hour[i] + bar_h <= 2 or not np.isfinite(sd[i]) or sd[i] <= 0: continue
            if armed[1] is not None: ext[1] = max(ext[1], h[i])
            if armed[-1] is not None: ext[-1] = min(ext[-1], l[i])
            for side in (1, -1):
                if armed[side] is not None and armed[side] < i and (day[i], side) not in done and day[i + 1] == day[i]:
                    hit = (l[i] <= vw[i] < c[i]) if side > 0 else (h[i] >= vw[i] > c[i])
                    if hit:
                        stop = l[i] if side > 0 else h[i]; tgt = ext[side]; ent = o[i + 1]
                        risk = side * (ent - stop)
                        if risk > 3 * RT * ent and side * (tgt - ent) > 0:
                            r = trade(o, h, l, c, day, i + 1, side, stop, tgt) / risk - RT * ent / risk
                            rows.append((d.index[i + 1], coin, side, r, risk / ent, side * (tgt - ent) / ent))
                        done.add((day[i], side)); armed[side] = None
            if armed[1] is None and (day[i], 1) not in done and c[i] >= vw[i] + 2 * sd[i]: armed[1], ext[1] = i, h[i]
            if armed[-1] is None and (day[i], -1) not in done and c[i] <= vw[i] - 2 * sd[i]: armed[-1], ext[-1] = i, l[i]
        elig = np.flatnonzero((hour + bar_h > 2) & (hour < 23 - bar_h))
        pool[coin] = (o, h, l, c, day, elig)
    df = pd.DataFrame(rows, columns=["ts", "coin", "side", "R", "sp", "tp"]).sort_values("ts")
    if len(df) < 50:
        print(f"  {tf}: only {len(df)} trades"); return
    ctrl = []
    for _ in range(30):
        acc = []
        for coin, side, sp, tp in zip(df.coin, df.side, df.sp, df.tp):
            o, h, l, c, day, elig = pool[coin]; eb = int(elig[rg.integers(0, len(elig))]); ent = o[eb]
            acc.append(trade(o, h, l, c, day, eb, side, ent * (1 - side * sp), ent * (1 + side * tp)) / (ent * sp) - RT / sp)
        ctrl.append(np.mean(acc))
    cm = float(np.mean(ctrl)); R = df.R
    mon = df.groupby(df.ts.dt.to_period("M")).R.mean(); t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = R[df.ts < mid].mean(), R[df.ts >= mid].mean()
    ok = R.mean() > 0 and R.mean() > cm and t > 2 and h1 > 0 and h2 > 0
    lab = f"{tf}m" if tf != 1 else "1h"
    print(f"  {lab}: {len(df)} trades  win {(R>0).mean()*100:.0f}%  median stop {df.sp.median()*100:.2f}%  median target {df.tp.median()*100:.2f}%")
    print(f"      avg {R.mean():+.3f}R  random {cm:+.3f}R  excess {R.mean()-cm:+.3f}R  monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)})"
          f"  halves {h1:+.3f}/{h2:+.3f}  long {R[df.side>0].mean():+.3f}  short {R[df.side<0].mean():+.3f}  {'PASS' if ok else 'REJECT'}")
rg = np.random.default_rng(zlib.crc32(b"vwap_bounce"))
print("\n  VWAP bounce after a 2-SD extension, target = the extension extreme\n")
run(OF.coins5(), OF.load_flow5, 15, 0.25, rg)
run(SR.universe(), EA.load_bars, 1, 1.0, rg)
