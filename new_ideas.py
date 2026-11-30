#!/usr/bin/env python3
"""new_ideas.py -- four new strategies, fixed before the first run, one run each.
Data: oos_book panels (63 coins daily, 2023-26). Costs 0.085%/side + funding.
Bar (4 ideas): excess over control > 0 in PRE (2023) and FIT, monthly t of excess > 2.2.
1 LOW-VOL     score = -(30-day vol to t-1); long 6 lowest vol, short 6 highest; each side
              scaled by 1/vol so both sides carry equal risk; hold 7, 7 sub-books
2 MAX         score = -(largest daily return in the last 30 days to t-1); long 6 / short 6
              equal weight; hold 7, 7 sub-books
3 LIQ REBOUND when the top-20 equal-weight basket fell >10% over the 3 days to t-1 AND the
              average 3-day log OI change across coins with OI < -0.10: long the basket for
              5 days (no re-entry while in). Control: random days, same count and hold.
4 MOM+OI      score = cross-sectional rank of 21-day return + rank of 7-day OI change
              (coins with OI only); long top 5 / short bottom 5; hold 7, 7 sub-books
Controls for 1, 2, 4: random scores on the same universe (40 seeds)."""
import zlib, math, numpy as np, pandas as pd
import oos_book as OB, published as PB
P = OB.build_panels(); PX, R, FN, OI, dates = P["PX"], P["R"], P["FN"], P["OI"], P["dates"]; T, C = PX.shape
has_oi = np.asarray(P["has_oi"], bool)
vol30 = pd.DataFrame(R).rolling(30, min_periods=20).std().to_numpy()
max30 = pd.DataFrame(R).rolling(30, min_periods=20).max().to_numpy()
def ctrl(n, hold, cols=None, seeds=40, sleeve=OB.run_sleeve):
    return np.array([sleeve(OB.sig_random(C, zlib.crc32(f"ni{n}{s}".encode())), PX, R, FN, n, hold, hold, None, cols)
                     if cols is not None else
                     sleeve(OB.sig_random(C, zlib.crc32(f"ni{n}{s}".encode())), PX, R, FN, n, hold, hold, None)
                     for s in range(seeds)])
def report(name, real, cm):
    exc = real - cm; per = PB.periods(dates); ok = True
    print(f"  {name}")
    for pn, m in per.items():
        t, up, nm = PB.mt(dates[m], exc[m])
        print(f"    {pn:<4} Sharpe {PB.sharpe(real[m]):5.2f} ({real[m].mean()*365*100:+6.1f}%/yr)  control {PB.sharpe(cm[m]):5.2f}"
              f"  excess {PB.sharpe(exc[m]):5.2f}  t {t:5.2f}  {up}/{nm} months")
        if pn in ("PRE", "FIT") and PB.sharpe(exc[m]) <= 0: ok = False
        if pn == "ALL" and t <= 2.2: ok = False
    print(f"    verdict: {'PASS' if ok else 'REJECT'}\n")
print(f"\n  Four new ideas -- {C} coins, {dates[0].date()} -> {dates[-1].date()}\n")
# 1 low-vol with risk-balanced legs: implement by passing score, then rescale inside a custom sleeve
def lowvol_sleeve(sig, PX, R, FN, n, hold, phases, stop, cols=None):
    acc = np.zeros(T)
    for ph in range(phases):
        w_prev = np.zeros(C); out = np.zeros(T)
        for t in range(OB.WARMUP, T):
            r = np.nan_to_num(R[t]); fn = np.nan_to_num(FN[t]); carry = np.sum(w_prev * r) - np.sum(w_prev * fn)
            if (t - ph) % hold: out[t] = carry; continue
            s = np.asarray(sig(t), float).copy(); v = vol30[t - 1]
            ok = np.isfinite(s) & np.isfinite(PX[t]) & np.isfinite(v) & (v > 0)
            if ok.sum() < 2 * n + 2: out[t] = carry; continue
            idx = np.flatnonzero(ok); o = idx[np.argsort(s[idx])]; L, S = o[-n:], o[:n]
            w = np.zeros(C); w[L] = 1 / v[L]; w[S] = -1 / v[S]
            w[L] *= 0.5 / w[L].sum(); w[S] *= 0.5 / -w[S].sum()
            out[t] = np.sum(w * r) - np.abs(w - w_prev).sum() * OB.FEE - np.sum(w * fn); w_prev = w
        acc += out
    return acc / phases
lv = lambda t: -vol30[t - 1]
real = lowvol_sleeve(lv, PX, R, FN, 6, 7, 7, None)
cm = np.mean([lowvol_sleeve(OB.sig_random(C, zlib.crc32(f"lv{s}".encode())), PX, R, FN, 6, 7, 7, None) for s in range(40)], axis=0)
report("1  LOW-VOL (long calm 6, short wild 6, equal risk)", real, cm)
# 2 MAX
real = OB.run_sleeve(lambda t: -max30[t - 1], PX, R, FN, 6, 7, 7, None)
report("2  MAX / lottery (short biggest recent spike)", real, ctrl(6, 7).mean(axis=0))
# 3 liquidation rebound
liq = np.nanmedian(P["QV"], axis=0); top20 = np.argsort(np.nan_to_num(liq, nan=-1))[-20:]
bask = np.nanmean(np.where(np.isfinite(R[:, top20]), R[:, top20], np.nan), axis=1)
b3 = pd.Series(1 + np.nan_to_num(bask)).rolling(3).apply(np.prod, raw=True).to_numpy() - 1
loi = np.log(np.where(OI > 0, OI, np.nan)); doi = loi - np.vstack([np.full((3, C), np.nan), loi[:-3]])
oi3 = np.nanmean(np.where(has_oi, doi, np.nan), axis=1)
events, t = [], OB.WARMUP
while t < T - 6:
    if b3[t - 1] < -0.10 and oi3[t - 1] < -0.10:
        events.append(t); t += 5; continue
    t += 1
def bask_ret(t0): return np.prod(1 + np.nan_to_num(bask[t0:t0 + 5])) - 1 - 2 * OB.FEE
ev = [bask_ret(t0) for t0 in events]
rg = np.random.default_rng(zlib.crc32(b"liq"))
cr = [np.mean([bask_ret(int(rg.integers(OB.WARMUP, T - 6))) for _ in events]) for _ in range(200)] if events else [0]
print(f"  3  LIQUIDATION REBOUND: {len(events)} events" + (f"  avg 5-day {np.mean(ev)*100:+.2f}%  random days {np.mean(cr)*100:+.2f}%"
      f"  win {np.mean(np.array(ev)>0)*100:.0f}%  worst {min(ev)*100:+.1f}%" if events else ""))
print(f"    dates: {', '.join(str(dates[e].date()) for e in events)}")
print(f"    verdict: {'too few events for a verdict (needs ~30+)' if len(events) < 30 else 'see numbers'}\n")
# 4 momentum + OI
def rank(x):
    r = np.full(C, np.nan); ok = np.isfinite(x); r[ok] = pd.Series(x[ok]).rank().to_numpy(); return r
lp = np.log(PX)
def momoi(t):
    if t < 23: return np.full(C, np.nan)
    m = lp[t - 1] - lp[t - 22]; o = loi[t - 1] - loi[t - 8]
    m[~has_oi] = np.nan; o[~has_oi] = np.nan
    return rank(m) + rank(o)
real = OB.run_sleeve(momoi, PX, R, FN, 5, 7, 7, None, has_oi)
report("4  MOMENTUM + OI growth (coins with OI)", real, ctrl(5, 7, has_oi).mean(axis=0))
