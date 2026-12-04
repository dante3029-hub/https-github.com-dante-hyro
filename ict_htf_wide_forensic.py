"""Forensic checks for ict_htf_wide.py
 1 FUTURE TAMPER: scramble every price after bar K; every trade that EXITED before K must be identical.
 2 RANDOM-WALK NULL: replace each coin's 1h bars by a random walk with the same hourly volatility, OHLC built
   from 12 ticks per hour (path-consistent); the setups must show NO edge over random (excess ~0, t inside +/-2)."""
import math, numpy as np, pandas as pd
import event_audit as EA, short_risk as SR, fvg_revisit as FV, ict_eqhl as Q, ict_ob as OB, ict_htf_align as A, ict_htf_wide as W
def trade_list(d, mode):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    F = A.hourly_filter(d); DA = W.daily_atr_hourly(d); busy = -1; out = []
    for i, side, e, stop, kind in sorted(A.trades(o, h, l, c, mode), key=lambda x: x[0]):
        if i <= busy or not np.isfinite(e) or F[i] != side or not np.isfinite(DA[i]): continue
        wide = e - side * DA[i]; stop = min(stop, wide) if side > 0 else max(stop, wide)
        r = OB.limit_resolve(o, h, l, c, i, side, e, stop) if kind == "limit" else Q.resolve(o, h, l, c, i, side, stop)
        if r is None: continue
        busy = OB.exit_bar(h, l, c, i, side, e, stop); out.append((i, busy, side, round(r, 10)))
    return out
coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
print("\n 1 FUTURE TAMPER")
ok = True; rg = np.random.default_rng(1)
for coin in coins[:4]:
    d = EA.load_bars(coin, 1)
    for K in (len(d) // 3, 2 * len(d) // 3):
        d2 = d.copy(); f = np.exp(np.cumsum(rg.normal(0, 0.02, len(d) - K)))
        for col in ("open", "high", "low", "close"): d2.iloc[K:, d2.columns.get_loc(col)] *= f
        d2["high"] = d2[["open", "high", "low", "close"]].max(axis=1); d2["low"] = d2[["open", "high", "low", "close"]].min(axis=1)
        for mode in ("revisit", "flip"):
            a = [x for x in trade_list(d, mode) if x[1] < K - 1]; b = [x for x in trade_list(d2, mode) if x[1] < K - 1]
            # daily filter at day boundaries: the day containing K can change, so compare trades exiting before that day
            cut = d.index[K].normalize() - pd.Timedelta(days=1)
            a = [x for x in a if d.index[x[1]] < cut]; b = [x for x in b if d.index[x[1]] < cut]
            same = a == b; ok &= same
            if not same: print(f"   {coin} K={K} {mode}: MISMATCH {len(a)} vs {len(b)}")
print(f"   {'PASS: no trade before the tampered point changed' if ok else 'FAIL'}")
print("\n 2 RANDOM-WALK NULL (same pipeline, fake prices)")
rows = {m: [] for m in ("revisit", "flip")}; rg2 = np.random.default_rng(2)
for coin in coins:
    d = EA.load_bars(coin, 1)
    if d is None or len(d) < 1000: continue
    lr = np.log(d.close).diff().dropna().to_numpy(); sig = lr.std(); n = len(d)
    tick = d.close.iloc[0] * np.exp(np.cumsum(rg2.normal(0, sig / math.sqrt(12), n * 12 + 1)))   # 12 ticks per hour:
    seg = np.lib.stride_tricks.sliding_window_view(tick, 13)[::12][:n]                              # path-consistent OHLC
    fake = pd.DataFrame({"open": seg[:, 0], "close": seg[:, -1], "high": seg.max(axis=1), "low": seg.min(axis=1),
                         "volume": 1.0}, index=d.index)
    oo, hh, ll, cc = (fake[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    F = A.hourly_filter(fake); allowed = {s: np.flatnonzero(F[100:n - Q.MAXB - 1] == s) + 100 for s in (1, -1)}
    for mode in rows:
        for i, b, side, r in trade_list(fake, mode):
            if len(allowed[side]) == 0: continue
            e = oo[i] if True else None
            ctl = [Q.resolve(oo, hh, ll, cc, s, side, oo[s] * (1 - side * 0.074)) for s in rg2.choice(allowed[side], 10)]
            ctl = [x for x in ctl if x is not None]
            rows[mode].append((fake.index[i], r, np.mean(ctl)))
for mode, rr in rows.items():
    df = pd.DataFrame(rr, columns=["ts", "r", "ctrl"]); df["x"] = df.r - df.ctrl
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    print(f"   {mode:<8} {len(df):5d} trades on fake prices: avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f}"
          f"  -> {'OK (no edge on fake data)' if abs(t) < 2 else 'SUSPICIOUS'}")
