#!/usr/bin/env python3
"""basis_pairs.py -- three checks, rules fixed before running. Daily data, 63 coins, 2023-26.
1 BENCHMARK  equal-weight buy & hold of the 10 most liquid coins (and ETH alone)
             vs the crypto book (trend + carry + momentum at equal risk)
2 BASIS      long spot + short perp on a coin, held only while its trailing 7-day
             average funding (to t-1) is positive; earns the funding, no direction.
             10 most liquid coins, equal weight. Costs 0.085%/side on BOTH legs at
             entry and exit. Spot-perp spread drift NOT modelled (small on majors).
3 PAIRS      15 most liquid coins (105 pairs). Each day, for each pair: hedge ratio
             = 60-day OLS of log prices to t-1; spread z-score over 30 days to t-1.
             Enter when |z| > 2 and 60-day return correlation > 0.7: long the cheap
             leg, short the rich leg (beta-weighted, gross 1). Exit when |z| < 0.5
             or after 10 days. 0.17% round trip per leg. Control: same pair and
             hold, random entry day and random direction (40 seeds).
             Verdict: excess > 0, monthly t > 2, both halves > 0."""
import zlib, math, numpy as np, pandas as pd
import oos_book as OB
P = OB.build_panels(); PX, R, FN, dates = P["PX"], P["R"], P["FN"], P["dates"]; T, C = PX.shape
liq = np.nanmedian(P["QV"], axis=0); order = np.argsort(np.nan_to_num(liq, nan=-1))[::-1]
coins = list(P["coins"]) if "coins" in P else [str(i) for i in range(C)]
w0 = OB.WARMUP
def sh(x): x = np.asarray(x); return x.mean() / x.std() * math.sqrt(365) if x.std() > 0 else 0
def dd(x): eq = np.cumprod(1 + np.asarray(x)); return (eq / np.maximum.accumulate(eq) - 1).min()
# 1 benchmark
top10 = order[:10]
bh = np.nanmean(np.nan_to_num(R[w0:, top10]), axis=1)
book = pd.read_csv("results/crypto_candidates_daily.csv", index_col=0, parse_dates=True)
book = book[(book != 0).any(axis=1)]; v = book.std()
bk = (book[["trend", "carry", "momentum"]] / v[["trend", "carry", "momentum"]]).mean(axis=1)
bk = bk * (pd.Series(bh).std() / bk.std())          # scale the book to buy & hold's volatility
print("\n  1 BENCHMARK (same volatility as buy & hold)")
print(f"    buy & hold top-10 coins : {np.mean(bh)*365*100:+6.1f}%/yr  Sharpe {sh(bh):.2f}  worst DD {dd(bh)*100:.0f}%")
eth = [j for j in range(C) if "ETH" == str(coins[j]).upper()]
if eth:
    e = np.nan_to_num(R[w0:, eth[0]]); print(f"    buy & hold ETH          : {e.mean()*365*100:+6.1f}%/yr  Sharpe {sh(e):.2f}  worst DD {dd(e)*100:.0f}%")
print(f"    crypto book (scaled)    : {bk.mean()*365*100:+6.1f}%/yr  Sharpe {sh(bk):.2f}  worst DD {dd(bk)*100:.0f}%")
print(f"    correlation book vs buy & hold: {np.corrcoef(bk.values[-len(bh):], bh[-len(bk):])[0,1]:+.2f}")
# 2 basis
f7 = pd.DataFrame(FN).rolling(7, min_periods=5).mean().values
pnl = np.zeros(T); held_prev = np.zeros(C, bool)
for t in range(w0, T):
    held = np.zeros(C, bool); held[top10] = np.nan_to_num(f7[t - 1, top10]) > 0
    held &= np.isfinite(PX[t])
    n = max(held.sum(), 1)
    inc = np.sum(np.where(held_prev, FN[t], 0.0)) / 10      # each coin = 1/10 of capital
    turn = np.sum(held != held_prev) / 10 * 2 * 0.00085     # two legs per change
    pnl[t] = inc - turn; held_prev = held
b = pnl[w0:]; mid = len(b) // 2
print("\n  2 BASIS (long spot / short perp while funding is positive)")
print(f"    {b.mean()*365*100:+.1f}%/yr  Sharpe {sh(b):.2f}  worst DD {dd(b)*100:.1f}%  halves {b[:mid].mean()*365*100:+.1f}% / {b[mid:].mean()*365*100:+.1f}%")
by = pd.Series(b, index=dates[w0:]); print("    by year: " + "  ".join(f"{y}:{x*100:+.1f}%" for y, x in by.groupby(by.index.year).sum().items()))
# 3 pairs
top15 = order[:15]; lp = np.log(PX)
rows = []
for a_i in range(15):
    for b_i in range(a_i + 1, 15):
        i, j = top15[a_i], top15[b_i]; t = 70
        while t < T - 2:
            x, y = lp[t - 60:t, i], lp[t - 60:t, j]
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))): t += 1; continue
            beta = np.polyfit(y, x, 1)[0]
            s = lp[t - 30:t, i] - beta * lp[t - 30:t, j]
            z = (s[-1] - s.mean()) / (s.std() + 1e-12)
            rc = np.corrcoef(np.diff(x), np.diff(y))[0, 1]
            if abs(z) > 2 and rc > 0.7 and 0.2 < beta < 5:
                d = -np.sign(z)                       # z>0: i rich -> short i, long j
                wi, wj = d / (1 + beta), -d * beta / (1 + beta)
                ex = t
                for k in range(t, min(t + 10, T - 1)):
                    sk = lp[k, i] - beta * lp[k, j]
                    zk = (sk - s.mean()) / (s.std() + 1e-12)
                    ex = k
                    if abs(zk) < 0.5: break
                r = wi * (PX[ex, i] / PX[t - 1, i] - 1) + wj * (PX[ex, j] / PX[t - 1, j] - 1) - 0.0017
                rows.append((dates[t], i, j, t, ex, r, beta)); t = ex + 1
            else:
                t += 1
df = pd.DataFrame(rows, columns=["ts", "i", "j", "t", "ex", "r", "beta"])
rg = np.random.default_rng(zlib.crc32(b"pairs"))
ctrl = []
for _ in range(40):
    acc = []
    for i, j, t0, ex, beta in zip(df.i, df.j, df.t, df.ex, df.beta):
        h = ex - t0; t = int(rg.integers(70, T - h - 2)); d = rg.choice([-1, 1])
        wi, wj = d / (1 + beta), -d * beta / (1 + beta)
        x = wi * (PX[t + h, i] / PX[t - 1, i] - 1) + wj * (PX[t + h, j] / PX[t - 1, j] - 1) - 0.0017
        if np.isfinite(x): acc.append(x)
    ctrl.append(np.mean(acc))
cm = np.mean(ctrl); mon = df.groupby(df.ts.dt.to_period("M")).r.mean()
tm = mon.mean() / (mon.std(ddof=1) / math.sqrt(len(mon))); m2 = df.ts.iloc[len(df) // 2]
h1, h2 = df.r[df.ts < m2].mean(), df.r[df.ts >= m2].mean()
ok = df.r.mean() - cm > 0 and tm > 2 and h1 > 0 and h2 > 0
print("\n  3 PAIRS (15 coins, 105 pairs)")
print(f"    {len(df)} trades  win {(df.r>0).mean()*100:.0f}%  avg {df.r.mean()*100:+.3f}%  random {cm*100:+.3f}%"
      f"  monthly t {tm:+.2f} ({int((mon>0).sum())}/{len(mon)})  halves {h1*100:+.3f}% / {h2*100:+.3f}%  worst {df.r.min()*100:+.1f}%  {'PASS' if ok else 'REJECT'}")
