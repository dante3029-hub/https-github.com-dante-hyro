"""dante_alt_filters.py -- PRE-REGISTERED (17 Dec 2026, committed before running): can another filter REPLACE the daily
Supertrend on the PROVEN Dante system (4h and 8h, new exit, volume > 1.5x kept)? 25 coins, 2023-26, same fees and
random control as dante_st_system.py. (The first commit of this file was a broken stub that only re-ran the 1h test;
the rules below were fixed before any 4h/8h result was seen.)
FILTERS  FD daily Supertrend (current)   F0 none   F1 12h Supertrend   F2 EMA 200 on the chart timeframe
         F3 Choppiness(14) < 50   F4 ADX(14) > 25
BAR  a filter replaces the daily only if, on that timeframe, its avg R beats FD in BOTH halves and its excess t > 2.3;
     even then it must pass 2019-23 before use."""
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
        if kind == "FD":
            return P
        if kind == "F0":
            f = tr
        elif kind == "F1":
            f = HS.htf_dir(d1h, d.index, tf, "12h")
        elif kind == "F2":
            ema = pd.Series(P["c"]).ewm(span=200, adjust=False).mean().to_numpy()
            f = np.sign(P["c"] - ema); f[:200] = np.nan
        elif kind == "F3":
            f = np.where(chop(P["h"], P["l"], P["c"]) < 50, tr, 0.0)
        else:
            f = np.where(adx(P["h"], P["l"], P["c"]) > 25, tr, 0.0)
        P["daily"] = f
        return P
    return prep


NAMES = {"FD": "daily ST (current)", "F0": "no filter", "F1": "12h Supertrend", "F2": "EMA 200", "F3": "Choppiness < 50",
         "F4": "ADX > 25"}
if __name__ == "__main__":
    for tf in ("4h", "8h"):
        bars, raw = D.load(tf)
        res = {}
        print(f"\n== {tf} ==", flush=True)
        for k, nm in NAMES.items():
            D.prep = make(k)
            df = D.run(bars, raw, tf, np.random.default_rng(2026))
            D.report(f"{k} {nm}", df, tmin=2.3)
            if df is not None and len(df):
                mid = df.ts.sort_values().iloc[len(df) // 2]
                res[k] = (df.r.mean(), df[df.ts < mid].r.mean(), df[df.ts >= mid].r.mean(), len(df), df.r.sum())
        b = res["FD"]
        print(f"  PRE-REGISTERED VERDICT {tf} (replace the daily only if it beats it in both halves AND t > 2.3 above)")
        for k in list(NAMES)[1:]:
            a, h1, h2, n, tot = res[k]
            print(f"    {k} {NAMES[k]:<16} avg {a:+.3f}R  halves {h1:+.3f} / {h2:+.3f}  total {tot:+.0f}R  ({n} trades)  "
                  f"{'beats daily in both halves' if (h1 > b[1] and h2 > b[2]) else 'no'}")
        print(f"    (daily ST: {b[0]:+.3f}R, halves {b[1]:+.3f} / {b[2]:+.3f}, total {b[4]:+.0f}R, {b[3]} trades)", flush=True)
