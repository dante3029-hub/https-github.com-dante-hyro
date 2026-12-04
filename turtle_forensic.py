"""turtle_forensic.py -- forensic checks on turtle.py (4 Dec 2026)
 1 FUTURE TAMPER  scramble all prices after day K: positions and book returns up to day K must not change
 2 RANDOM-WALK NULL  same pipeline on fake prices (daily bars built from 24 path-consistent ticks, each coin's
                  real daily vol): System 2 must show no edge over its shifted control (|t| < 2), 5 fake worlds"""
import zlib, math, numpy as np, pandas as pd
import turtle as TU, hist_test as HT, event_audit as EA, short_risk as SR, fvg_revisit as FV
cols = {}
for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
    d = EA.load_bars(coin, 1).resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    if len(d) > 300: cols[coin] = d
idx = pd.DatetimeIndex(sorted(set().union(*[set(d.index) for d in cols.values()])))
M = lambda f: pd.DataFrame({k: v[f] for k, v in cols.items()}).reindex(idx).to_numpy(float, copy=True)
H, L, C = M("high"), M("low"), M("close"); T, N = C.shape
def book(H, L, C):
    R = np.full_like(C, np.nan); R[1:] = C[1:] / C[:-1] - 1
    sig = np.column_stack([TU.positions(H[:, j], L[:, j], C[:, j], 55, 20) for j in range(N)])
    return sig, R, HT.vol_book(sig, C, R, np.zeros((T, N)))
print("\n 1 FUTURE TAMPER")
s0, R0, b0 = book(H, L, C); rg = np.random.default_rng(3); ok = True
for K in (400, 800, 1100):
    f = np.exp(np.cumsum(rg.normal(0, 0.05, (T - K, N)), axis=0)); H2, L2, C2 = H.copy(), L.copy(), C.copy()
    H2[K:] *= f; L2[K:] *= f; C2[K:] *= f
    s1, _, b1 = book(H2, L2, C2)
    same = np.array_equal(np.nan_to_num(s0[:K], nan=9), np.nan_to_num(s1[:K], nan=9)) and np.allclose(b0[:K], b1[:K])
    ok &= same and not np.allclose(b0[K + 2:], b1[K + 2:]); print(f"   K={K}: before K unchanged: {same}")
print(f"   {'PASS' if ok else 'FAIL'}")
print("\n 2 RANDOM-WALK NULL (System 2 on fake prices)")
vol = np.nanstd(np.diff(np.log(C), axis=0), axis=0); ts = []
for w in range(5):
    g = np.random.default_rng(100 + w); tick = np.exp(np.cumsum(g.normal(0, vol / math.sqrt(24), (T * 24 + 1, N)), axis=0)) * 100
    seg = np.stack([tick[i * 24:(i + 1) * 24 + 1] for i in range(T)])        # T x 25 x N
    Hf, Lf, Cf = seg.max(axis=1), seg.min(axis=1), seg[:, -1]
    Hf[np.isnan(C)] = Lf[np.isnan(C)] = Cf[np.isnan(C)] = np.nan               # same listing gaps as the real coins
    sig, R, real = book(Hf, Lf, Cf)
    ctrl = np.mean([HT.vol_book(HT.shifted(sig, zlib.crc32(f"null{w}{s}".encode())), Cf, R, np.zeros((T, N))) for s in range(20)], axis=0)
    exc = (real - ctrl)[HT.WARMUP:]; m = pd.Series(exc, index=idx[HT.WARMUP:]).resample("ME").sum(); m = m[m != 0]
    t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m))); ts.append(t)
    r = real[HT.WARMUP:]; print(f"   fake world {w+1}: Sharpe {r.mean()/r.std()*math.sqrt(365):+.2f}  excess t {t:+.2f}")
print(f"   {'PASS (no edge on fake prices)' if max(abs(x) for x in ts) < 2 else 'SUSPICIOUS'}   real data was: Sharpe 0.79, t +1.67 (2023-26); 1.14, t +2.07 (2020-23)")
