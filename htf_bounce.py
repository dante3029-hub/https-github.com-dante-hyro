#!/usr/bin/env python3
"""htf_bounce.py -- 1h bounce off the nearest higher-timeframe level. Pre-registered, one run.
  levels  confirmed swing lows/highs (3-bar pivots) on 4h AND daily bars, usable only once
          confirmed (pivot bar + 3 bars, at that bar's close)
  long    1h low comes within 0.2% of (or below) the nearest HTF support under the prior close,
          and the 1h candle closes ABOVE that level and green  -> buy next 1h open
  stop    level - 0.5 x ATR14(1h)
  target  nearest HTF resistance above the entry; skip unless reward >= 1.5 x risk
  exit    stop / target / 120 bars; stop+target same bar = stop; gaps fill at the open
  short   mirror at the nearest HTF resistance
  one trade per level; 1R must exceed 0.51%; costs 0.17% round trip
  control random 1h entries, same coin and side, same stop % and target %
  verdict avg R > 0, beats random, monthly t > 2, both halves > 0
  data    top 30 coins, 1h, Feb 2023 - Sep 2026"""
import zlib, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV
RT, K, HOLD = 0.0017, 3, 120
def htf_levels(d, rule):
    """For a resample rule, list of (known_at_timestamp, price, kind) for confirmed pivots."""
    b = d.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    h, l = b.high.to_numpy(), b.low.to_numpy(); idx = b.index; step = pd.Timedelta(rule)
    out = []
    for p in range(K, len(b) - K):
        known = idx[p + K] + step                      # close of the confirming bar
        if h[p] == h[p - K:p + K + 1].max() and (h[p - K:p + K + 1] == h[p]).sum() == 1:
            out.append((known, h[p], "R"))
        if l[p] == l[p - K:p + K + 1].min() and (l[p - K:p + K + 1] == l[p]).sum() == 1:
            out.append((known, l[p], "S"))
    return out
def atr(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.vstack([h - l, abs(h - pc), abs(l - pc)]), axis=0)
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
def trade(o, h, l, c, eb, side, stop, tgt):
    ent = o[eb]
    for j in range(eb, min(eb + HOLD, len(c))):
        if (l[j] <= stop) if side > 0 else (h[j] >= stop):
            px = stop if j == eb else (min(stop, o[j]) if side > 0 else max(stop, o[j]))
            return side * (px - ent)
        if (h[j] >= tgt) if side > 0 else (l[j] <= tgt):
            px = tgt if j == eb else (max(tgt, o[j]) if side > 0 else min(tgt, o[j]))
            return side * (px - ent)
    return side * (c[min(eb + HOLD, len(c)) - 1] - ent)
def setups(d):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = atr(h, l, c); ts = d.index
    lv = sorted(htf_levels(d, "4h") + htf_levels(d, "1D"), key=lambda x: x[0])
    known_S, known_R, used, k, out = [], [], set(), 0, []
    for t in range(1, len(c) - 1):
        bar_close = ts[t] + pd.Timedelta("1h")
        while k < len(lv) and lv[k][0] <= bar_close:
            (known_S if lv[k][2] == "S" else known_R).append(lv[k][1]); k += 1
        known_S, known_R = known_S[-60:], known_R[-60:]
        prev = c[t - 1]
        sup = max([x for x in known_S if x < prev], default=None)
        res = min([x for x in known_R if x > prev], default=None)
        if sup is not None and ("S", sup) not in used and l[t] <= sup * 1.002 and c[t] > sup and c[t] > o[t]:
            stop = sup - 0.5 * a[t]; ent = o[t + 1]
            tg = min([x for x in known_R if x > ent], default=None)
            if tg is not None and ent > stop and (tg - ent) >= 1.5 * (ent - stop):
                out.append((t + 1, 1, stop, tg)); used.add(("S", sup))
        if res is not None and ("R", res) not in used and h[t] >= res * 0.998 and c[t] < res and c[t] < o[t]:
            stop = res + 0.5 * a[t]; ent = o[t + 1]
            tg = max([x for x in known_S if x < ent], default=None)
            if tg is not None and stop > ent and (ent - tg) >= 1.5 * (stop - ent):
                out.append((t + 1, -1, stop, tg)); used.add(("R", res))
    return out
rg = np.random.default_rng(zlib.crc32(b"htf_bounce")); rows, pool = [], {}
for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
    d = EA.load_bars(coin, 1)
    if d is None or len(d) < 2000: continue
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    for eb, side, stop, tg in setups(d):
        ent = o[eb]; risk = abs(ent - stop)
        if risk / ent <= 3 * RT: continue
        r = trade(o, h, l, c, eb, side, stop, tg) / risk - RT * ent / risk
        rows.append((d.index[eb], coin, side, r, risk / ent, abs(tg - ent) / ent))
    pool[coin] = (o, h, l, c)
df = pd.DataFrame(rows, columns=["ts", "coin", "side", "R", "sp", "tp"]).sort_values("ts")
ctrl = []
for _ in range(30):
    acc = []
    for coin, side, sp, tp in zip(df.coin, df.side, df.sp, df.tp):
        o, h, l, c = pool[coin]; eb = int(rg.integers(300, len(c) - HOLD - 2)); ent = o[eb]
        acc.append(trade(o, h, l, c, eb, side, ent * (1 - side * sp), ent * (1 + side * tp)) / (ent * sp) - RT / sp)
    ctrl.append(np.mean(acc))
cm = float(np.mean(ctrl)); R = df.R
mon = df.groupby(df.ts.dt.to_period("M")).R.mean(); t = mon.mean() / (mon.std(ddof=1) / np.sqrt(len(mon)))
mid = df.ts.iloc[len(df) // 2]; h1, h2 = R[df.ts < mid].mean(), R[df.ts >= mid].mean()
ok = R.mean() > 0 and R.mean() > cm and t > 2 and h1 > 0 and h2 > 0
print(f"\n  1h bounce off nearest 4h/daily level, stop beyond it, target next HTF level\n")
print(f"  {len(df)} trades ({(df.side>0).sum()} long / {(df.side<0).sum()} short)  win {(R>0).mean()*100:.0f}%"
      f"  median stop {df.sp.median()*100:.2f}%  median target {df.tp.median()*100:.2f}%")
print(f"  avg {R.mean():+.3f}R  random (same stop/target) {cm:+.3f}R  excess {R.mean()-cm:+.3f}R")
print(f"  monthly t {t:+.2f} ({int((mon>0).sum())}/{len(mon)} months)  halves {h1:+.3f} / {h2:+.3f}"
      f"  long {R[df.side>0].mean():+.3f}  short {R[df.side<0].mean():+.3f}   verdict: {'PASS' if ok else 'REJECT'}")
