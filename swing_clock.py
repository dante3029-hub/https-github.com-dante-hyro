#!/usr/bin/env python3
"""swing_clock.py -- port of "Swing Clock [GBB]" (engine 2.1-2.4, tables, P_in forecast), Standard
preset (k 2.5, ATR 14, wicks), and two pre-registered ways to trade it. One run.
  A  CONFIRMATION: position = direction of the live swing (flips when a swing confirms)
  B  ODDS: once ready (30 kept swings per direction), take the reversal when P_in >= 0.5
     (the indicator's "likely in"), else follow the live swing
  bars 12h and 1D, top 30 coins, 2023-26; equal volatility, gross 1; 0.085%/side
  control: signals circularly shifted (40 seeds); reference: plain Supertrend 10/3
  verdict: excess > 0 in both halves, monthly t > 2"""
import math, zlib, numpy as np, pandas as pd
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import st_structure as S
import hist_test as HT, event_audit as EA, short_risk as SR, fvg_revisit as FV
K, NATR, DISCARD, M_HAZ, WARM, HZN = 2.5, 14, 2, 80.0, 30, 2
def cell_of(d, rho, g, r):
    rc = min(max(rho, 0.0), 1.0); ri = min(int(rc / 0.2), 4)
    gi = 0 if g <= 0 else 1 if g <= 2 else 2 if g <= 5 else 3
    xi = 0 if r < 1.5 else 1 if r < 2.5 else 2 if r < 4.0 else 3
    return (0 if d > 0 else 1) * 80 + ri * 16 + gi * 4 + xi, rc, ri
def run_coin(h, l, c):
    n = len(c); out_dir = np.full(n, np.nan); out_pin = np.full(n, np.nan); ready_at = np.zeros(n, bool)
    hz = np.zeros(800); margR = np.zeros(40); baseR = np.zeros(6)
    nTr, trSum, rma, atr, cPrev = 0, 0.0, np.nan, np.nan, np.nan
    started = False; sid = 0; kept = [0, 0]; live = []
    for t in range(n):
        if not (np.isfinite(h[t]) and np.isfinite(l[t]) and np.isfinite(c[t])): continue
        tr = h[t] - l[t] if not np.isfinite(cPrev) else max(h[t] - l[t], abs(h[t] - cPrev), abs(l[t] - cPrev))
        nTr += 1
        if nTr < NATR: trSum += tr
        elif nTr == NATR: rma = (trSum + tr) / NATR
        else: rma = (rma * (NATR - 1) + tr) / NATR
        atr = rma if nTr >= NATR else np.nan; cPrev = c[t]; conf = False
        if not started:
            if np.isfinite(atr):
                started = True; d = 1.0; b0 = t; p0 = l[t]; atr0 = atr; pe = h[t]; be = t; atre = atr; deep = c[t]
        else:
            hi = h[t] if d > 0 else -l[t]; lo = l[t] if d > 0 else -h[t]; cl = c[t] if d > 0 else -c[t]
            peU, deepU = pe * d, deep * d
            if hi > peU: peU, be, atre, deepU = hi, t, atr, cl
            else: deepU = min(deepU, lo)
            pe, deep = peU * d, deepU * d
            if peU - deepU >= K * atre:
                conf = True; cB1 = be; cDir = d; sid += 1
                d = -d; p0 = pe; b0 = be; atr0 = atre; pe = deep; be = t; atre = atr; deep = c[t]
        if not started: continue
        if conf:                                           # absorb the finished swing's labelled bars
            if sid - 1 >= DISCARD and live:
                di = 0 if cDir > 0 else 1; kept[di] += 1
                for tt, cc, rv in live:
                    yin = 1.0 if cB1 <= tt else 0.0; yn = 1.0 if cB1 <= tt + HZN else 0.0; yc = 1.0 if t <= tt + HZN else 0.0
                    hz[cc * 5:cc * 5 + 5] += (1.0, yin, yn, yc, yin - rv)
                    mi = (di * 5 + min(int(rv / 0.2), 4)) * 4
                    margR[mi:mi + 4] += (1.0, yn, yc, yin - rv); baseR[di * 3:di * 3 + 3] += (1.0, yn, yc)
            live = []
        rho = d * (pe - c[t]) / (K * atre); ext = d * (pe - p0) / atr0
        cc, rc, ri = cell_of(d, rho, t - be, ext / K); live.append((t, cc, rc))
        di = 0 if d > 0 else 1; mi = (di * 5 + ri) * 4; nm = margR[mi]
        resM = margR[mi + 3] / (nm + M_HAZ); n0 = hz[cc * 5]
        pin = min(max(rc + (hz[cc * 5 + 4] + M_HAZ * resM) / (n0 + M_HAZ), 0.0), 1.0)
        out_dir[t] = d; out_pin[t] = pin; ready_at[t] = kept[0] >= WARM and kept[1] >= WARM
    return out_dir, out_pin, ready_at
def evaluate(rule, per_year, coins):
    dates, H, L, C, R = S.panel(rule, coins); T, N = C.shape; FN = np.zeros((T, N))
    A = np.full((T, N), np.nan); B = np.full((T, N), np.nan); rdy = 0
    for j in range(N):
        dr, pin, ready = run_coin(H[:, j], L[:, j], C[:, j])
        A[:, j] = dr
        B[:, j] = np.where(ready & (pin >= 0.5), -dr, dr); rdy += ready.mean()
    st = np.column_stack([HT.supertrend_dir(H[:, j], L[:, j], C[:, j]) for j in range(N)])
    sh = lambda x: x.mean() / x.std() * math.sqrt(per_year) if x.std() > 0 else 0
    print(f"  {rule}: odds model ready on {rdy / N * 100:.0f}% of bars (needs 30 finished swings per direction)")
    for name, sig in (("plain Supertrend (reference)", st), ("A  swing confirmation", A), ("B  odds: reverse when likely in", B)):
        real = HT.vol_book(sig, C, R, FN)
        ctrl = np.mean([HT.vol_book(HT.shifted(sig, zlib.crc32(f"sc{rule}{name}{s}".encode())), C, R, FN) for s in range(40)], axis=0)
        r = real[HT.WARMUP:]; exc = (real - ctrl)[HT.WARMUP:]; half = len(exc) // 2
        m = pd.Series(exc, index=dates[HT.WARMUP:]).resample("ME").sum(); m = m[m != 0]; t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
        ok = sh(exc[:half]) > 0 and sh(exc[half:]) > 0 and t > 2
        print(f"     {name:<34} Sharpe {sh(r):5.2f}  {r.mean()*per_year*100:+6.1f}%/yr  excess H1 {sh(exc[:half]):5.2f} H2 {sh(exc[half:]):5.2f}"
              f"  t {t:+.2f} ({int((m>0).sum())}/{len(m)} mo)" + ("" if "reference" in name else f"  {'PASS' if ok else 'REJECT'}"))
    print()
coins = FV.top_by_liquidity(SR.universe(), EA.load_bars, 30)
print("\n  Swing Clock [GBB], Standard (k 2.5) -- top 30 coins, 2023-26\n")
evaluate("12h", 730, coins); evaluate("1D", 365, coins)
