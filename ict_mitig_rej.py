#!/usr/bin/env python3
"""ict_mitig_rej.py -- ICT mitigation blocks and rejection blocks (4 Dec 2026). Fixed before running.
  swings     3 bars each side, usable only once confirmed (3 bars later)
  MITIGATION bearish: swing high A, swing low B, then a LOWER swing high C (< A), then within 100 bars of C's
             confirmation a CLOSE below B. Zone = last up candle in the 5 bars up to C (else candle C).
             First bar within 100 bars after that close whose high reaches the zone low -> short limit at the
             zone low (or that bar's open if above); stop = max(zone high, high of C). Bullish = mirror.
  REJECTION  bearish: confirmed swing high whose upper wick >= 2 x body. Zone = body top .. wick high.
             First bar within 100 bars after confirmation whose high reaches the body top -> short limit there
             (or the open if above); stop = the wick high. Bullish = mirror.
  trade      2R, 48 bars, 0.17% round trip
  FIX (4 Dec, after the random-walk null only, before any real run): entry = NEXT bar's open after the touch,
             resolved exactly like the control. The limit-fill version counted stops but not targets inside the
             fill bar, which with sub-bar stops gave t -10 to -25 on fake prices.
  selection  candidates SORTED BY ENTRY BAR, then one trade per coin at a time
  control    20 random bars, same coin/side/stop %, market entry
  verdict    1h/4h/12h x 2 = 6 cells: monthly t > 2.5, both halves > 0, AND average R > 0
  null       python3 ict_mitig_rej.py --null : same pipeline on path-consistent random-walk 1h bars"""
import sys, math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, ict_eqhl as Q, ict_ob as OB
K = 3
def pivots(x):
    n = len(x); return [i for i in range(K, n - K) if x[i] == x[i - K:i + K + 1].max()]
def mitigation(o, h, l, c):
    n = len(c); out = []
    for side, hi, lo in ((-1, h, l), (1, -l, -h)):                  # side = trade direction; bullish uses mirrored series
        cl = c if side < 0 else -c; op = o if side < 0 else -o
        P = pivots(hi); V = pivots(-lo)
        for A, C in zip(P, P[1:]):
            if not hi[C] < hi[A]: continue
            Bs = [v for v in V if A < v < C]
            if not Bs: continue
            B = min(Bs, key=lambda v: lo[v]); lvl = lo[B]; conf = C + K
            m = next((j for j in range(conf, min(conf + 100, n - 1)) if cl[j] < lvl), None)
            if m is None: continue
            k = next((j for j in range(C, max(C - 5, 0), -1) if cl[j] > op[j]), C)
            zh, zl = hi[k], lo[k]; stop = max(zh, hi[C])
            i = next((j for j in range(m + 1, min(m + 101, n - 1)) if hi[j] >= zl), None)
            if i is None: continue
            e = max(zl, op[i])
            out.append((i, side, e if side < 0 else -e, stop if side < 0 else -stop))
    return out
def rejection(o, h, l, c):
    n = len(c); out = []
    for i in pivots(h):
        top = max(o[i], c[i]); body = abs(c[i] - o[i]); wick = h[i] - top
        if wick < 2 * body or wick <= 0: continue
        j = next((j for j in range(i + K + 1, min(i + K + 101, n - 1)) if h[j] >= top), None)
        if j is not None: out.append((j, -1, max(top, o[j]), h[i]))
    for i in pivots(-l):
        bot = min(o[i], c[i]); body = abs(c[i] - o[i]); wick = bot - l[i]
        if wick < 2 * body or wick <= 0: continue
        j = next((j for j in range(i + K + 1, min(i + K + 101, n - 1)) if l[j] <= bot), None)
        if j is not None: out.append((j, 1, min(bot, o[j]), l[i]))
    return out
def evaluate(bars_by_coin, kind, rg):
    rows = []
    for coin, d in bars_by_coin.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close")); n = len(c); busy = -1
        cands = mitigation(o, h, l, c) if kind == "mitigation" else rejection(o, h, l, c)
        for i, side, e, stop in sorted(cands, key=lambda x: x[0]):
            if i <= busy or not (np.isfinite(e) and np.isfinite(stop)) or (e - stop) * side <= 0: continue
            i += 1                                            # FIX: market entry at the NEXT open after the touch
            if i >= n - 1 or not np.isfinite(o[i]): continue
            e = o[i]
            if (e - stop) * side <= 0: continue               # already through the stop: no trade
            r = Q.resolve(o, h, l, c, i, side, stop)
            if r is None: continue
            busy = OB.exit_bar(h, l, c, i, side, e, stop); pct = abs(stop - e) / e; ctl = []
            for s in rg.integers(60, n - Q.MAXB - 1, 20):
                cr = Q.resolve(o, h, l, c, s, side, o[s] * (1 - side * pct))
                if cr is not None: ctl.append(cr)
            rows.append((d.index[i], side, r, np.mean(ctl), pct))
    df = pd.DataFrame(rows, columns=["ts", "side", "r", "ctrl", "pct"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    return df, t, h1, h2, m
def fake_world(real, seed):
    g = np.random.default_rng(seed); out = {}
    for coin, d in real.items():
        n = len(d); sig = np.log(d.close).diff().std()
        tick = 100 * np.exp(np.cumsum(g.normal(0, sig / math.sqrt(12), n * 12 + 1)))
        seg = np.lib.stride_tricks.sliding_window_view(tick, 13)[::12][:n]
        out[coin] = pd.DataFrame({"open": seg[:, 0], "high": seg.max(axis=1), "low": seg.min(axis=1), "close": seg[:, -1]}, index=d.index)
    return out
if __name__ == "__main__":
    coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
    if "--null" in sys.argv:
        real = {c: EA.load_bars(c, 1) for c in coins}; real = {k: v for k, v in real.items() if v is not None and len(v) > 1000}
        print("\n  RANDOM-WALK NULL, 1h (must show no edge: |t| < 2)\n")
        for kind in ("mitigation", "rejection"):
            for w in range(2):
                df, t, h1, h2, m = evaluate(fake_world(real, 50 + w), kind, np.random.default_rng(w))
                print(f"  {kind:<11} fake world {w+1}: {len(df):6d} trades  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}"
                      f"  {'OK' if abs(t) < 2 else 'SUSPICIOUS'}")
        sys.exit(0)
    rg = np.random.default_rng(20261209)
    print("\n  ICT mitigation and rejection blocks -- top 30, 2023-26\n")
    for kind in ("mitigation", "rejection"):
        for tf in (1, 4, 12):
            bars = {c: EA.load_bars(c, tf) for c in coins}; bars = {k: v for k, v in bars.items() if v is not None and len(v) > 400}
            df, t, h1, h2, m = evaluate(bars, kind, rg)
            ok = t > 2.5 and h1 > 0 and h2 > 0 and df.r.mean() > 0
            print(f"  {kind:<11}{tf:>3}h {len(df):6d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R"
                  f"  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  stop {df.pct.median()*100:.1f}%  {'PASS' if ok else 'REJECT'}")
