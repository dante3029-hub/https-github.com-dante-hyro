#!/usr/bin/env python3
"""forensic_engines.py -- attack the engines behind the passing crypto strategies:
oos_book.run_sleeve (momentum, carry, OI rank on 2023-26), published.trend_book
(trend 2023-26), hist_test.run_sleeve / vol_book / supertrend_dir (2020-23)."""
import numpy as np, pandas as pd
import oos_book as OB, published as PB, hist_test as HT
FAILS = []
def ok(n, c, d=""):
    print(f"  [{'PASS' if c else 'FAIL'}] {n}" + (f" -- {d}" if d else ""))
    if not c: FAILS.append(n)
rg = np.random.default_rng(3)
T, C = 600, 30
def world(seed, mr=False):
    g = np.random.default_rng(seed)
    r = g.normal(0, 0.04, (T, C))
    PX = 100 * np.exp(np.cumsum(r, axis=0))
    R = np.full((T, C), np.nan); R[1:] = PX[1:] / PX[:-1] - 1
    FN = g.normal(0.0001, 0.0003, (T, C))
    H, L = PX * 1.02, PX * 0.98
    return PX, R, FN, H, L

# ---- 1 hand case: 2-coin-per-side book, known answer
PX = np.ones((40, 4)); R = np.zeros((40, 4)); FN = np.zeros((40, 4))
R[31] = [0.10, 0.05, -0.05, -0.10]          # day 31 returns
score = lambda t: np.array([4.0, 3.0, 2.0, 1.0])   # long coins 0, short coin 3 (n=1)
old = OB.WARMUP; OB.WARMUP = 30
out = OB.run_sleeve(score, PX, R, FN, 1, 1, 1, None)
OB.WARMUP = old
# weights from day 30: +0.5 coin0, -0.5 coin3, fee on entry 1.0*FEE at day30, day31 pnl 0.5*0.10 + 0.5*0.10 = 0.10
ok("1 hand case (run_sleeve): day-31 P&L = 0.5*10% + 0.5*10% = 10%", abs(out[31] - 0.10) < 1e-12, f"got {out[31]:.6f}")
ok("1 hand case: entry day pays fee on gross 1.0", abs(out[30] + 1.0 * OB.FEE) < 1e-12, f"got {out[30]:.6f}")

# ---- 2 future tamper on every engine
def tamper(name, fn):
    bad = 0
    for k in range(6):
        PX, R, FN, H, L = world(100 + k)
        cut = int(rg.integers(200, 500))
        a = fn(PX, R, FN, H, L)
        PX2, R2, FN2, H2, L2 = PX.copy(), R.copy(), FN.copy(), H.copy(), L.copy()
        noise = np.exp(rg.normal(0, 0.5, (T - cut, C)))
        PX2[cut:] *= noise; H2[cut:] *= noise; L2[cut:] *= noise
        R2[cut:] = rg.normal(0, 0.2, (T - cut, C)); FN2[cut:] = rg.normal(0, 0.01, (T - cut, C))
        b = fn(PX2, R2, FN2, H2, L2)
        bad += not np.allclose(a[:cut], b[:cut], atol=1e-12)
    ok(f"2 future tamper: {name}", bad == 0, f"{bad}/6 changed before the cutoff")
lp = lambda PX: np.log(PX)
tamper("momentum (oos_book.run_sleeve)", lambda PX, R, FN, H, L: OB.run_sleeve(
    (lambda t, l=lp(PX): l[t-1] - l[t-22] if t >= 23 else np.full(C, np.nan)), PX, R, FN, 6, 7, 7, None))
tamper("carry (oos_book.run_sleeve)", lambda PX, R, FN, H, L: OB.run_sleeve(
    (lambda t, f=pd.DataFrame(FN).rolling(7, min_periods=5).mean().values: -f[t-1] if t >= 8 else np.full(C, np.nan)), PX, R, FN, 5, 7, 7, None))
tamper("trend (published.trend_book)", lambda PX, R, FN, H, L: PB.trend_book(PX, R, FN, np.ones(C, bool)))
tamper("momentum (hist_test.run_sleeve)", lambda PX, R, FN, H, L: HT.run_sleeve(
    (lambda t, l=lp(PX): l[t-1] - l[t-22] if t >= 23 else np.full(C, np.nan)), PX, R, FN, 6, 7, 7))
def ht_trend(PX, R, FN, H, L):
    px = pd.DataFrame(PX); s10, s40 = px.rolling(10).mean().values, px.rolling(40).mean().values
    return HT.vol_book(np.where(np.isfinite(s40), np.where(s10 > s40, 1.0, -1.0), np.nan), PX, R, FN)
tamper("trend (hist_test.vol_book)", ht_trend)
tamper("supertrend (hist_test)", lambda PX, R, FN, H, L: HT.vol_book(
    np.column_stack([HT.supertrend_dir(H[:, j], L[:, j], PX[:, j]) for j in range(C)]), PX, R, FN))

# ---- 3 the two engines agree with each other (independently written copies)
PX, R, FN, H, L = world(7)
l = np.log(PX); f = lambda t: l[t-1] - l[t-22] if t >= 23 else np.full(C, np.nan)
oldw = OB.WARMUP; OB.WARMUP = HT.WARMUP
a = OB.run_sleeve(f, PX, R, FN, 6, 7, 7, None); b = HT.run_sleeve(f, PX, R, FN, 6, 7, 7)
OB.WARMUP = oldw
ok("3 oos_book and hist_test sleeve engines give the same P&L", np.allclose(a, b, atol=1e-12), f"max diff {np.abs(a-b).max():.2e}")
px = pd.DataFrame(PX); s10, s40 = px.rolling(10).mean().values, px.rolling(40).mean().values
sig = np.where(np.isfinite(s10) & np.isfinite(s40), np.where(s10 > s40, 1.0, -1.0), np.nan)
oldw = OB.WARMUP; OB.WARMUP = HT.WARMUP
c1 = PB.trend_book(PX, R, FN, np.ones(C, bool)); c2 = HT.vol_book(sig, PX, R, FN)
OB.WARMUP = oldw
ok("3 published and hist_test trend engines give the same P&L", np.allclose(c1, c2, atol=1e-12), f"max diff {np.abs(c1-c2).max():.2e}")

# ---- 4 random walks: no edge vs control (many worlds)
ex_m, ex_t, ex_c = [], [], []
for k in range(25):
    PX, R, FN, H, L = world(1000 + k); FN[:] = 0
    l = np.log(PX)
    m = OB.run_sleeve(lambda t: l[t-1] - l[t-22] if t >= 23 else np.full(C, np.nan), PX, R, FN, 6, 7, 7, None)
    mc = OB.run_sleeve(OB.sig_random(C, k), PX, R, FN, 6, 7, 7, None)
    ex_m.append(m[OB.WARMUP:].mean() - mc[OB.WARMUP:].mean())
    px = pd.DataFrame(PX); s10, s40 = px.rolling(10).mean().values, px.rolling(40).mean().values
    sig = np.where(np.isfinite(s40), np.where(s10 > s40, 1.0, -1.0), np.nan)
    t1 = HT.vol_book(sig, PX, R, FN); t0 = HT.vol_book(HT.shifted(sig, k), PX, R, FN)
    ex_t.append(t1[HT.WARMUP:].mean() - t0[HT.WARMUP:].mean())
def tstat(x): x = np.array(x); return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
ok("4 random walks: momentum shows no edge", abs(tstat(ex_m)) < 3, f"t {tstat(ex_m):+.2f}")
ok("4 random walks: trend shows no edge", abs(tstat(ex_t)) < 3, f"t {tstat(ex_t):+.2f}")
# positive control: trending worlds MUST show a trend edge
ex_p = []
for k in range(15):
    g = np.random.default_rng(2000 + k)
    drift = np.repeat(g.normal(0, 0.004, (T // 60, C)), 60, axis=0)
    PX = 100 * np.exp(np.cumsum(drift + g.normal(0, 0.03, (T, C)), axis=0))
    R = np.full((T, C), np.nan); R[1:] = PX[1:] / PX[:-1] - 1; FN = np.zeros((T, C))
    px = pd.DataFrame(PX); s10, s40 = px.rolling(10).mean().values, px.rolling(40).mean().values
    sig = np.where(np.isfinite(s40), np.where(s10 > s40, 1.0, -1.0), np.nan)
    ex_p.append(HT.vol_book(sig, PX, R, FN)[HT.WARMUP:].mean() - HT.vol_book(HT.shifted(sig, k), PX, R, FN)[HT.WARMUP:].mean())
ok("4 positive control: trending worlds DO show a trend edge", tstat(ex_p) > 3, f"t {tstat(ex_p):+.2f}")
print(f"\n  {'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
