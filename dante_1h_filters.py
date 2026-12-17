"""dante_1h_filters.py -- PRE-REGISTERED (17 Dec 2026, committed before running): which filter, instead of the daily
Supertrend, helps Dante's system on 1h? Dante's system with the new exit (no TP1, exit on the main ST flip), volume
> 1.5x kept, 25 coins, 2023-26, fees 0.085%/side, same random-entry control as dante_st_system.py.

FILTERS (each fixed, one setting, all known at the flip candle's close)
  F0  none (baseline)
  F1  4h Supertrend(10,3) of the last closed 4h candle points the same way
  F2  12h Supertrend(10,3) of the last closed 12h candle points the same way
  F3  price on the right side of the 1h EMA 200 (long above, short below)
  F4  ADX(14) > 25 on 1h (trending market, either direction)
  F5  Choppiness Index(14) < 50 on 1h (not choppy, either direction)
BAR (5 filters tried): a filter counts only if excess over random t > 2.5, avg R > 0 after fees, both halves > 0,
and it beats F0 in both halves.
"""
import numpy as np
import pandas as pd
import dante_st_system as D
import dante_exit_test as X
import htf_st as HS

D.simulate = X.VARIANTS["B no TP1, ST flip only"]
_prep = D.prep


def adx(h, l, c, n=14):
    up = np.r_[0, np.diff(h)]; dn = np.r_[0, -np.diff(l)]
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    w = lambda x: pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    atr = w(tr); pdi = 100 * w(pdm) / atr; mdi = 100 * w(mdm) / atr
    dx = 100 * abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, np.nan)
    return w(np.nan_to_num(dx))


def chop(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    s = pd.Series(tr).rolling(n).sum(); rng = pd.Series(h).rolling(n).max() - pd.Series(l).rolling(n).min()
    return (100 * np.log10(s / rng.replace(0, np.nan)) / np.log10(n)).to_numpy()


def make(kind):
    def prep(d, d1h, tf):
        P = _prep(d, d1h, tf); tr = P["tr"].astype(float)
        if kind == "F0":
            f = tr
        elif kind == "F1":
            f = HS.htf_dir(d1h, d.index, tf, "4h")
        elif kind == "F2":
            f = HS.htf_dir(d1h, d.index, tf, "12h")
        elif kind == "F3":
            ema = pd.Series(P["c"]).ewm(span=200, adjust=False).mean().to_numpy()
            f = np.sign(P["c"] - ema); f[:200] = np.nan
        elif kind == "F4":
            f = np.where(adx(P["h"], P["l"], P["c"]) > 25, tr, 0.0)
        else:
            f = np.where(chop(P["h"], P["l"], P["c"]) < 50, tr, 0.0)
        P["daily"] = f
        return P
    return prep


NAMES = {"F0": "no filter", "F1": "4h Supertrend", "F2": "12h Supertrend", "F3": "EMA 200 (1h)",
         "F4": "ADX > 25", "F5": "Choppiness < 50"}
bars, raw = D.load("1h")
res = {}
for k, nm in NAMES.items():
    D.prep = make(k)
    df = D.run(bars, raw, "1h", np.random.default_rng(2026))
    D.report(f"{k} {nm}", df, tmin=2.5)
    if df is not None and len(df):
        mid = df.ts.sort_values().iloc[len(df) // 2]
        res[k] = (df.r.mean(), df[df.ts < mid].r.mean(), df[df.ts >= mid].r.mean(), len(df))
print("\n  PRE-REGISTERED VERDICT (also needs t > 2.5 vs random above)")
b = res.get("F0")
for k in list(NAMES)[1:]:
    if k in res and b:
        a, h1, h2, n = res[k]
        ok = a > 0 and h1 > 0 and h2 > 0 and h1 > b[1] and h2 > b[2]
        print(f"    {k} {NAMES[k]:<16} avg {a:+.3f}R  halves {h1:+.3f} / {h2:+.3f}  ({n} trades)  "
              f"{'beats no-filter in both halves' if ok else 'no'}")
