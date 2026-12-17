"""dante_filter40.py -- PRE-REGISTERED (17 Dec 2026, committed before running): 40 filters tried in place of / on top of
the daily Supertrend(10,3) on the PROVEN Dante system (4h and 8h, new exit, volume > 1.5x kept). 25 coins (the ones
with open-interest data), 2023-26, same fees and random control as dante_st_system.py.
All daily / weekly values come from the last COMPLETED day / week. Order flow is known at the flip candle's close
(open interest lagged one hour to be safe: see claude/sr-break-retraction.md for why).

DIRECTIONAL (replace the daily filter: longs only when it says up, shorts only when it says down)
  1-4   daily Supertrend 10/2, 10/4, 14/3, 20/3          5-8   daily close vs EMA 20 / 50 / 100 / 200
  9     daily EMA 20 vs EMA 50                           10    daily SMA 10 vs SMA 40
  11-12 daily MACD(12,26,9) histogram / MACD line sign   13    daily RSI(14) vs 50
  14    daily close vs Donchian(20) middle               15    daily Heikin-Ashi candle colour
  16    daily DI+ vs DI- (14)                            17    daily Ichimoku: close above / below the cloud
  18    daily Parabolic SAR                              19    daily Aroon(25) up vs down
  20    daily ROC(20) sign                               21    daily EMA 20 slope
  22    daily linear-regression slope (20)               23    daily Vortex(14)
  24    daily Stochastic %K(14) vs 50                    25    daily CCI(20) sign
  26    daily Hull MA(20) slope                          27-28 weekly Supertrend(10,3) / weekly close vs EMA 20
GATES ON TOP OF THE DAILY FILTER (daily filter AND ...)
  29 daily ADX(14) > 20   30 daily Choppiness(14) < 50   31 daily ATR% above its 100-day median
  32 daily Bollinger(20,2) width above its 20-day average
ORDER FLOW (on top of the daily filter unless said)
  33 flip-candle taker delta agrees (buyers > sellers for a long)   34 20-candle cumulative delta agrees
  35 flip-candle delta / volume > 10% in the trade's direction       36 open interest rose over the flip candle
  37 open interest higher than 20 candles ago                        38 funding not crowded (long only if last funding
     <= 0.01%, short only if >= 0; coins without funding data pass)
  39 flip-candle delta agrees, NO daily filter                       40 open interest rose over the flip candle, NO daily
BAR (40 tried, so strict) stage 1 here: avg R beats the daily filter in BOTH halves on 4h AND on 8h, 4h total R at
  least 90% of the daily filter's, and 4h excess t at least the daily filter's (2.22). Stage 2: the never-seen 2019-23
  data, beating the daily filter in both halves on 4h and 8h again. Nothing changes in the book without stage 2.
"""
import os, sys, math
import numpy as np, pandas as pd
import dante_st_system as D
import dante_exit_test as X
import hist_test as HT

D.simulate = X.VARIANTS["B no TP1, ST flip only"]
_prep = D.prep
REPO = "/home/claude/https-github.com-dante-hyro"


# ---------------------------------------------------------------- indicator helpers (daily)
def ema(x, n): return x.ewm(span=n, adjust=False).mean()
def wma(x, n):
    w = np.arange(1, n + 1, dtype=float)
    return x.rolling(n).apply(lambda a: np.dot(a, w) / w.sum(), raw=True)
def rma(x, n): return x.ewm(alpha=1 / n, adjust=False).mean()
def sgn(x): return np.sign(x).where(x.notna())


def true_range(d):
    pc = d.close.shift(1)
    return pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)


def psar(h, l, af0=0.02, step=0.02, mx=0.2):
    n = len(h); out = np.full(n, np.nan)
    if n < 3: return out
    up = True; af = af0; ep = h[0]; sar = l[0]
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar: up = False; sar = ep; ep = l[i]; af = af0
            elif h[i] > ep: ep = h[i]; af = min(af + step, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar: up = True; sar = ep; ep = h[i]; af = af0
            elif l[i] < ep: ep = l[i]; af = min(af + step, mx)
        out[i] = 1.0 if up else -1.0
    return out


def st(d, n, m):
    return pd.Series(HT.supertrend_dir(d.high.to_numpy(float), d.low.to_numpy(float), d.close.to_numpy(float), n, m), index=d.index)


def daily_indicators(dd):
    """dict name -> Series on the daily index: +1 / -1 (direction) or bool gates."""
    c, h, l, o = dd.close, dd.high, dd.low, dd.open
    I = {}
    I[1], I[2], I[3], I[4] = st(dd, 10, 2.0), st(dd, 10, 4.0), st(dd, 14, 3.0), st(dd, 20, 3.0)
    for k, n in zip((5, 6, 7, 8), (20, 50, 100, 200)):
        e = ema(c, n); I[k] = sgn(c - e).where(c.index >= c.index[min(n, len(c) - 1)])
    I[9] = sgn(ema(c, 20) - ema(c, 50)); I[10] = sgn(c.rolling(10).mean() - c.rolling(40).mean())
    macd = ema(c, 12) - ema(c, 26); sig = ema(macd, 9); I[11] = sgn(macd - sig); I[12] = sgn(macd)
    dlt = c.diff(); rs = rma(dlt.clip(lower=0), 14) / rma((-dlt).clip(lower=0), 14); I[13] = sgn(100 - 100 / (1 + rs) - 50)
    I[14] = sgn(c - (h.rolling(20).max() + l.rolling(20).min()) / 2)
    hac = (o + h + l + c) / 4; hao = hac.copy(); hv = hac.to_numpy(); ov = np.empty(len(hv)); ov[0] = (o.iloc[0] + c.iloc[0]) / 2
    for i in range(1, len(hv)): ov[i] = (ov[i - 1] + hv[i - 1]) / 2
    I[15] = sgn(hac - pd.Series(ov, index=c.index))
    up = h.diff(); dn = -l.diff(); tr = true_range(dd)
    pdm = up.where((up > dn) & (up > 0), 0.0); mdm = dn.where((dn > up) & (dn > 0), 0.0)
    atr14 = rma(tr, 14); pdi = 100 * rma(pdm, 14) / atr14; mdi = 100 * rma(mdm, 14) / atr14
    I[16] = sgn(pdi - mdi)
    adx = rma(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), 14)
    ten = (h.rolling(9).max() + l.rolling(9).min()) / 2; kij = (h.rolling(26).max() + l.rolling(26).min()) / 2
    sa = ((ten + kij) / 2).shift(26); sb = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top, bot = np.maximum(sa, sb), np.minimum(sa, sb)
    I[17] = pd.Series(np.where(c > top, 1.0, np.where(c < bot, -1.0, 0.0)), index=c.index).where(sb.notna())
    I[18] = pd.Series(psar(h.to_numpy(float), l.to_numpy(float)), index=c.index)
    au = h.rolling(26).apply(lambda a: 100 * (25 - (25 - np.argmax(a))) / 25, raw=True)
    ad = l.rolling(26).apply(lambda a: 100 * (25 - (25 - np.argmin(a))) / 25, raw=True)
    I[19] = sgn(au - ad)
    I[20] = sgn(c / c.shift(20) - 1); I[21] = sgn(ema(c, 20).diff())
    x = np.arange(20, dtype=float); xm = x - x.mean()
    I[22] = sgn(c.rolling(20).apply(lambda a: np.dot(xm, a - a.mean()), raw=True))
    vmp = (h - l.shift(1)).abs().rolling(14).sum(); vmm = (l - h.shift(1)).abs().rolling(14).sum()
    I[23] = sgn(vmp - vmm)
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max(); I[24] = sgn(100 * (c - lo14) / (hi14 - lo14).replace(0, np.nan) - 50)
    tp = (h + l + c) / 3; md = tp.rolling(20).apply(lambda a: np.mean(np.abs(a - a.mean())), raw=True)
    I[25] = sgn((tp - tp.rolling(20).mean()) / (0.015 * md.replace(0, np.nan)))
    hull = wma(2 * wma(c, 10) - wma(c, 20), 4); I[26] = sgn(hull.diff())
    I[29] = adx > 20
    ch = 100 * np.log10(tr.rolling(14).sum() / (h.rolling(14).max() - l.rolling(14).min()).replace(0, np.nan)) / np.log10(14)
    I[30] = ch < 50
    ap = atr14 / c; I[31] = ap > ap.rolling(100, min_periods=50).median()
    bw = 4 * c.rolling(20).std() / c.rolling(20).mean(); I[32] = bw > bw.rolling(20).mean()
    return I


def weekly_indicators(dd):
    w = dd.resample("W-MON", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return {27: st(w, 10, 3.0), 28: sgn(w.close - ema(w.close, 20))}


def align(s, idx, tf, lag="1D"):
    s = pd.Series(np.asarray(s, dtype=float), index=s.index + pd.Timedelta(lag)).sort_index()
    t = idx + pd.Timedelta(tf)
    return s.reindex(s.index.union(t)).ffill().reindex(t).to_numpy()


CACHE = {}


def coin_data(coin, d1h):
    if coin in CACHE: return CACHE[coin]
    dd = d1h.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    I = daily_indicators(dd); W = weekly_indicators(dd)
    tk = pd.read_csv(f"{REPO}/taker_data/{coin}_1h.csv", usecols=["open_time", "volume", "delta"])
    tk.index = pd.to_datetime(tk.open_time, unit="ms"); tk = tk[~tk.index.duplicated()].sort_index()
    oi = pd.read_csv(f"{REPO}/oi_data/{coin}_oi_1h.csv"); oi = pd.Series(oi.open_interest.to_numpy(float),
                                                                          index=pd.to_datetime(oi.timestamp, unit="ms")).sort_index()
    oi = oi[~oi.index.duplicated()]
    fp = f"{REPO}/funding_data/{coin}_funding.csv"
    fu = None
    if os.path.exists(fp):
        f = pd.read_csv(fp); fu = pd.Series(f.rate.to_numpy(float), index=pd.to_datetime(f.ts, unit="ms")).sort_index()
        fu = fu[~fu.index.duplicated()]
    CACHE[coin] = (I, W, tk, oi, fu)
    return CACHE[coin]


def asof(s, t):
    return s.reindex(s.index.union(t)).ffill().reindex(t).to_numpy()


def make(k, coin_of):
    def prep(d, d1h, tf):
        P = _prep(d, d1h, tf)
        if k == 0: return P
        coin = coin_of[id(d1h)]; I, W, tk, oi, fu = coin_data(coin, d1h)
        FD = P["daily"]; tr = P["tr"].astype(float)
        if k <= 26:
            f = align(I[k], d.index, tf)
        elif k <= 28:
            f = align(W[k], d.index, tf, lag="7D")
        elif k <= 32:
            g = align(I[k].astype(float), d.index, tf) == 1.0; f = np.where(g, FD, 0.0)
        else:
            close_t = d.index + pd.Timedelta(tf)
            dl = tk.delta.resample(tf).sum().reindex(d.index).to_numpy(); vol = tk.volume.resample(tf).sum().reindex(d.index).to_numpy()
            if k in (33, 39):
                s = np.sign(dl); f = np.where(FD == s, FD, 0.0) if k == 33 else s
            elif k == 34:
                s = np.sign(pd.Series(dl).rolling(20).sum().to_numpy()); f = np.where(FD == s, FD, 0.0)
            elif k == 35:
                r = dl / np.where(vol > 0, vol, np.nan); s = np.where(r > 0.10, 1.0, np.where(r < -0.10, -1.0, 0.0)); f = np.where(FD == s, FD, 0.0)
            elif k in (36, 40):
                a = asof(oi, close_t - pd.Timedelta("1h")); b = asof(oi, d.index - pd.Timedelta("1h"))
                g = a > b; f = np.where(g, FD, 0.0) if k == 36 else np.where(g, tr, 0.0)
            elif k == 37:
                a = asof(oi, close_t - pd.Timedelta("1h")); b = asof(oi, close_t - pd.Timedelta("1h") - 20 * pd.Timedelta(tf))
                f = np.where(a > b, FD, 0.0)
            else:
                if fu is None:
                    f = FD
                else:
                    r = asof(fu, close_t); ok_long = ~(r > 0.0001); ok_short = ~(r < 0.0)
                    f = np.where((FD > 0) & ok_long, 1.0, np.where((FD < 0) & ok_short, -1.0, 0.0))
        P["daily"] = f
        return P
    return prep


NAMES = {0: "daily ST 10/3 (current)", 1: "daily ST 10/2", 2: "daily ST 10/4", 3: "daily ST 14/3", 4: "daily ST 20/3",
         5: "daily EMA 20", 6: "daily EMA 50", 7: "daily EMA 100", 8: "daily EMA 200", 9: "daily EMA 20 vs 50",
         10: "daily SMA 10/40", 11: "daily MACD hist", 12: "daily MACD line", 13: "daily RSI 50", 14: "daily Donchian mid",
         15: "daily Heikin-Ashi", 16: "daily DI+/DI-", 17: "daily Ichimoku cloud", 18: "daily Parabolic SAR",
         19: "daily Aroon", 20: "daily ROC 20", 21: "daily EMA 20 slope", 22: "daily regression slope", 23: "daily Vortex",
         24: "daily Stochastic 50", 25: "daily CCI", 26: "daily Hull MA slope", 27: "weekly Supertrend", 28: "weekly EMA 20",
         29: "daily + ADX > 20", 30: "daily + Choppiness < 50", 31: "daily + ATR% rising", 32: "daily + Bollinger expanding",
         33: "daily + candle delta", 34: "daily + 20-candle delta", 35: "daily + strong delta 10%", 36: "daily + OI rising",
         37: "daily + OI up 20 candles", 38: "daily + funding not crowded", 39: "candle delta, no daily", 40: "OI rising, no daily"}

if __name__ == "__main__":
    res = {}
    for tf in ("4h", "8h"):
        bars, raw = D.load(tf); coin_of = {id(v): k for k, v in raw.items()}
        print(f"\n== {tf}: {len(bars)} coins ==", flush=True)
        for k, nm in NAMES.items():
            D.prep = make(k, coin_of)
            df = D.run(bars, raw, tf, np.random.default_rng(2026))
            if df is None or not len(df):
                print(f"  {k:2d} {nm}: no trades", flush=True); continue
            m = (df.r - df.ctrl).groupby(df.ts.dt.to_period("M")).mean(); t = m.mean() / (m.std() / math.sqrt(len(m)))
            mid = df.ts.sort_values().iloc[len(df) // 2]
            h1, h2 = df[df.ts < mid].r.mean(), df[df.ts >= mid].r.mean()
            res[(tf, k)] = (df.r.mean(), h1, h2, len(df), df.r.sum(), t)
            print(f"  {k:2d} {nm:<28} {len(df):5d} trades  avg {df.r.mean():+.3f}R  halves {h1:+.3f} / {h2:+.3f}  "
                  f"total {df.r.sum():+5.0f}R  excess t {t:+.2f}", flush=True)
    print("\n  PRE-REGISTERED STAGE 1 (beat the daily filter in both halves on 4h AND 8h, 4h total >= 90%, 4h t >= daily's)")
    b4, b8 = res[("4h", 0)], res[("8h", 0)]
    winners = []
    for k in list(NAMES)[1:]:
        if ("4h", k) not in res or ("8h", k) not in res: continue
        a4, a8 = res[("4h", k)], res[("8h", k)]
        ok = (a4[1] > b4[1] and a4[2] > b4[2] and a8[1] > b8[1] and a8[2] > b8[2] and a4[4] >= 0.9 * b4[4] and a4[5] >= b4[5])
        if ok: winners.append(k)
    print("    goes to 2019-23: " + (", ".join(f"{k} {NAMES[k]}" for k in winners) if winners else "NONE"))
