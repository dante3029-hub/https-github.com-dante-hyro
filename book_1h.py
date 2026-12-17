"""book_1h.py -- FOR FUN (17 Dec 2026, Dante asked to see it): the whole crypto book run on 1h candles, every rule
counted in candles, no daily filter. Not a pre-registered test. 63 coins (taker_data 1h), 2023-26, fees 0.085%/side.
  Trend 10/40, ST(10,3)+structure, Turtle S2 (55/20, 2N) and the trend leg (their average), long/short,
  weights inverse to each coin's volatility, gross 1, held one candle at a time.
  Momentum: rank by 21-candle return, long top 6 / short bottom 6, 7 staggered candle slices, 0.5 gross per side.
Prints Sharpe (halves split 2025-01-05), return/yr, fees/yr, worst drawdown, monthly t, by year."""
import math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/tmp/rb")
from stocks_book import supertrend_dir, structure, turtle   # verbatim copies of mom_agree.py

FEE = 0.00085; SPLIT = pd.Timestamp("2025-01-05"); BPY = 24 * 365
folder = "taker_data"
C, H, L = {}, {}, {}
for f in sorted(os.listdir(folder)):
    if not f.endswith("_1h.csv"):
        continue
    d = pd.read_csv(os.path.join(folder, f), usecols=["open_time", "high", "low", "close"])
    d.index = pd.to_datetime(d.open_time, unit="ms"); d = d[~d.index.duplicated()].sort_index()
    k = f[:-7]; C[k], H[k], L[k] = d.close, d.high, d.low
C, H, L = pd.DataFrame(C), pd.DataFrame(H), pd.DataFrame(L)
R = C.pct_change(fill_method=None).clip(-0.5, 1.0)
print(f"{C.shape[1]} coins, {C.index[0].date()} -> {C.index[-1].date()}, {len(C)} hourly candles", flush=True)

sig = {"Trend 10/40": {}, "ST+structure": {}, "Turtle S2": {}}
for k in C.columns:
    c = C[k].to_numpy(float); h = H[k].to_numpy(float); l = L[k].to_numpy(float)
    ok = np.isfinite(c) & np.isfinite(h) & np.isfinite(l)
    cs = pd.Series(np.where(ok, c, np.nan))
    sig["Trend 10/40"][k] = np.sign(cs.rolling(10).mean() - cs.rolling(40).mean()).to_numpy()
    st = supertrend_dir(h, l, c); ms = structure(h, l, c)
    sig["ST+structure"][k] = np.where(np.isnan(ms), np.nan, np.where(st == ms, st, 0.0))
    sig["Turtle S2"][k] = turtle(h, l, c)
sig = {n: pd.DataFrame(v, index=C.index) for n, v in sig.items()}
with np.errstate(all="ignore"):
    sig["Trend leg (all 3)"] = pd.concat(list(sig.values())).groupby(level=0).mean()

vol = R.rolling(24 * 20, min_periods=24 * 5).std().shift(1)


FIXED = "--fixed" in sys.argv
def book(S):
    if FIXED:      # equal fixed size per coin: turnover only when a signal changes (no hourly re-weighting)
        n = C.notna().sum(axis=1).rolling(24 * 30, min_periods=1).max()
        w = S.div(n, axis=0).fillna(0.0).shift(1).fillna(0.0)
        gross = (w * R.fillna(0)).sum(axis=1); fee = w.diff().abs().sum(axis=1) * FEE
        return gross - fee, fee
    X = (S / vol).where(np.isfinite(S / vol))
    g = X.abs().sum(axis=1)
    w = X.div(g.where(g > 0), axis=0).fillna(0.0).shift(1).fillna(0.0)
    gross = (w * R.fillna(0)).sum(axis=1); fee = w.diff().abs().sum(axis=1) * FEE
    return gross - fee, fee


def momentum():
    mom = C / C.shift(21) - 1
    cnt = mom.notna().sum(axis=1); rk = mom.rank(axis=1, ascending=False)
    s = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    s[rk.le(6)] = 1.0; s[rk.gt(cnt.values[:, None] - 6) & mom.notna()] = -1.0; s[cnt < 12] = 0.0
    w = (s.rolling(7, min_periods=1).sum() / 7 * (0.5 / 6)).shift(1).fillna(0.0)
    gross = (w * R.fillna(0)).sum(axis=1); fee = w.diff().abs().sum(axis=1) * FEE
    return gross - fee, fee


def line(name, r, fee):
    r = r[r.index >= C.index[0] + pd.Timedelta(days=30)]
    sh = lambda x: x.mean() / x.std() * math.sqrt(BPY) if x.std() > 0 else 0.0
    m = r.resample("ME").sum(); t = m.mean() / (m.std() / math.sqrt(len(m)))
    eq = (1 + r).cumprod(); dd = (eq / eq.cummax() - 1).min()
    yrs = "  ".join(f"{y} {g.sum()*100:+.0f}%" for y, g in r.groupby(r.index.year))
    print(f"  {name:<18} Sharpe {sh(r):+.2f} (halves {sh(r[r.index < SPLIT]):+.2f} / {sh(r[r.index >= SPLIT]):+.2f})  "
          f"{r.mean()*BPY*100:+6.1f}%/yr  fees {fee.mean()*BPY*100:5.1f}%/yr  worst DD {dd*100:5.0f}%  t {t:+.2f}  | {yrs}", flush=True)


print("\n== THE BOOK ON 1h (for fun, not proven) ==")
for n, S in sig.items():
    r, fee = book(S); line(n, r, fee)
r, fee = momentum(); line("Momentum 21h 6/6", r, fee)
print("\nFor comparison, the daily versions (row 133 / verified book): Trend 10/40 0.47, ST+structure 0.61, Turtle 0.58 "
      "Sharpe, fees 3-4%/yr.")
