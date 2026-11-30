#!/usr/bin/env python3
"""full_process.py -- one complete discretionary-style process, rules fixed before running.
  level     revisit of this week's Monday high/low (mtf_bos rules)
  trend     4h close vs 4h EMA50 at the 4h bar before entry: long only above, short only below
  confirm   4h break of structure after the revisit, then a new 1h break (mtf_bos rules)
  stop      sweep-side structural stop from mtf_bos (1R)
  manage    50% off at +1R and stop to break-even; the rest trails the latest
            CONFIRMED 1h swing (low for longs / high for shorts), only ever tightening;
            hard exit at the close of bar 120 (5 days)
  fills     stop and target in the same bar = stop; gaps fill at the open
  costs     0.17% round trip on the full position; 1R must exceed 0.51%
  control   random 1h bars, same coin, side and stop %, identical management
  verdict   avg R > 0, beats random, monthly t > 2, both halves > 0
  data      top 30 coins, 1h, Feb 2023 - Sep 2026"""
import zlib, numpy as np, pandas as pd
import mtf_bos as M, level_bos as LB, event_audit as EA, short_risk as SR, fvg_revisit as FV
RT, HOLD = 0.0017, 120
def managed(o, h, l, c, sh, sl, eb, side, stop0):
    n = len(c); ent = o[eb]; risk = abs(ent - stop0)
    if eb >= n - 1 or risk / ent <= 3 * RT or side * (ent - stop0) <= 0: return None
    stop, half, booked = stop0, False, 0.0
    t1 = ent + side * risk
    for j in range(eb, min(eb + HOLD, n)):
        hit_stop = (l[j] <= stop) if side > 0 else (h[j] >= stop)
        if hit_stop:                                     # conservative: stop first
            px = stop if j == eb else (min(stop, o[j]) if side > 0 else max(stop, o[j]))
            rem = side * (px - ent) / risk
            return (0.5 * 1.0 + 0.5 * rem if half else rem) - RT * ent / risk, risk / ent
        if not half and ((h[j] >= t1) if side > 0 else (l[j] <= t1)):
            half, stop = True, ent                       # bank half at 1R, stop to break-even
        if half:                                         # trail behind confirmed swings (known at bar j close)
            sw = sl[j] if side > 0 else sh[j]
            if np.isfinite(sw) and side * (sw - stop) > 0 and side * (c[j] - sw) > 0:
                stop = sw
    last = min(eb + HOLD, n) - 1
    rem = side * (c[last] - ent) / risk
    return (0.5 + 0.5 * rem if half else rem) - RT * ent / risk, risk / ent
def run(rg):
    import pandas as pd
    rows, pool = [], {}
    coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
    for coin in coins:
        d = EA.load_bars(coin, 1)
        if d is None or len(d) < 2000: continue
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        sh, sl, _, _ = M.swings_conf(h, l)
        h4 = d["close"].resample("4h").last().dropna()
        e4 = h4.ewm(span=50, adjust=False).mean()
        trend4 = np.sign(h4 - e4).shift(1)               # last COMPLETED 4h bar, known at the next bar's start
        tr_at = trend4.reindex(d.index, method="ffill").to_numpy()
        for eb, side, stop in M.setups(d, pd.Timedelta("1h")):
            if eb >= len(c) or not np.isfinite(tr_at[eb]) or tr_at[eb] != side: continue
            res = managed(o, h, l, c, sh, sl, eb, side, stop)
            if res: rows.append((d.index[eb], coin, side, res[0], res[1]))
        pool[coin] = (o, h, l, c, sh, sl)
    df = pd.DataFrame(rows, columns=["ts", "coin", "side", "R", "sp"]).sort_values("ts")
    ctrl = []
    for _ in range(30):
        acc = []
        for coin, side, sp in zip(df.coin, df.side, df.sp):
            o, h, l, c, sh, sl = pool[coin]; eb = int(rg.integers(300, len(c) - HOLD - 2))
            r = managed(o, h, l, c, sh, sl, eb, side, o[eb] * (1 - side * sp))
            if r: acc.append(r[0])
        ctrl.append(np.mean(acc))
    cm = float(np.mean(ctrl)); R = df.R
    mon = df.groupby(df.ts.dt.to_period("M")).R.mean(); t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = R[df.ts < mid].mean(), R[df.ts >= mid].mean()
    ok = R.mean() > 0 and R.mean() > cm and t > 2 and h1 > 0 and h2 > 0
    print(f"\n  Full process (Monday level + 4h trend + 4h/1h structure + partials + trailing)\n")
    print(f"  {len(df)} trades  win {(R>0).mean()*100:.0f}%  median stop {df.sp.median()*100:.2f}%  avg {R.mean():+.3f}R"
          f"  random (same management) {cm:+.3f}R  excess {R.mean()-cm:+.3f}R")
    print(f"  best {R.max():+.1f}R  worst {R.min():+.2f}R  monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)} months)"
          f"  halves {h1:+.3f} / {h2:+.3f}  long {R[df.side>0].mean():+.3f}  short {R[df.side<0].mean():+.3f}")
    print(f"  verdict: {'PASS' if ok else 'REJECT'}")
run(np.random.default_rng(zlib.crc32(b"full_process")))
