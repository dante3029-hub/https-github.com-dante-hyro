"""seven_indicators.py -- PRE-REGISTERED (22 Dec 2026, committed before any real-data run): the "7 Best Indicators
for Trading Bots" card Dante sent (@DaviddDotTech), written as one bot exactly as the card describes it.

RULES (card wording -> rule)
  01 McGinley Dynamic (baseline, N=14): close above it -> longs only, below -> shorts only.
       MD = MD[1] + (C - MD[1]) / (N * (C / MD[1])^4), seeded with EMA 14 (TradingView's usual version).
  04 Supertrend(10,3) must agree with the baseline.
  03 ADX(14) >= 25 ("under 25, no trade").
  05 RSI(14) > 50 for longs, < 50 for shorts.
  06 Bollinger Band width (20, 2) expanding: width > width one bar ago.
  ENTRY: the first closed bar where all five agree (not on the bar before) -> enter at the next open.
  02 ATR(14): stop 1.5 x ATR from the entry price; size so the stop = 1R.
  07 Donchian(20) exit: long closes when a bar closes below the lowest low of the previous 20 bars (short mirrored),
       exit at the next open. Stop checked first on each bar (intrabar, worst case).
  Fees 0.085% per side, counted in R. One position per coin at a time.

CONTROL  20 random-entry twins per trade: same coin, same side, random entry bar, then the SAME stop and Donchian
  exit. Excess = trade R - twins' mean R.
DATA  25 coins (dante_st_system.load), 2023-26, timeframes 1h, 4h, 8h, 1D (4 tests). Split 2025-01-05.
BAR   monthly-clustered excess t >= 2.3, excess > 0 in both halves, avg R > 0 in both halves. Then 2019-23.
USAGE python3 seven_indicators.py ;  --selftest (random walk must fail, planted trend must pass)
"""
import sys, math
import numpy as np, pandas as pd
import dante_st_system as D

SPLIT = pd.Timestamp("2025-01-05")
FEE = 0.00085


def rma(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def indicators(d):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(c)
    # McGinley Dynamic 14
    ema14 = pd.Series(c).ewm(span=14, adjust=False).mean().to_numpy()
    md = np.full(n, np.nan); md[13] = ema14[13]
    for i in range(14, n):
        p = md[i - 1]; md[i] = p + (c[i] - p) / (14 * (c[i] / p) ** 4)
    # ATR 14 and Supertrend 10/3
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc))); tr[0] = h[0] - l[0]
    atr14 = rma(tr, 14); atr10 = rma(tr, 10)
    hl2 = (h + l) / 2; ub = hl2 + 3 * atr10; lb = hl2 - 3 * atr10
    st = np.zeros(n); fu, fl = ub.copy(), lb.copy(); dirn = 1
    for i in range(1, n):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if dirn == 1 and c[i] < fl[i]: dirn = -1
        elif dirn == -1 and c[i] > fu[i]: dirn = 1
        st[i] = dirn
    # ADX 14 (Wilder)
    up = h - np.r_[np.nan, h[:-1]]; dn = np.r_[np.nan, l[:-1]] - l
    pdm = np.where((up > dn) & (up > 0), up, 0.0); ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pdi = 100 * rma(pdm, 14) / atr14; ndi = 100 * rma(ndm, 14) / atr14
    dx = 100 * np.abs(pdi - ndi) / np.where(pdi + ndi == 0, np.nan, pdi + ndi)
    adx = rma(np.nan_to_num(dx), 14)
    # RSI 14
    ch = np.diff(c, prepend=c[0])
    rs = rma(np.where(ch > 0, ch, 0.0), 14) / np.where(rma(np.where(ch < 0, -ch, 0.0), 14) == 0, np.nan,
                                                        rma(np.where(ch < 0, -ch, 0.0), 14))
    rsi = 100 - 100 / (1 + rs); rsi = np.where(np.isnan(rsi), 100.0, rsi)
    # Bollinger width 20/2
    s = pd.Series(c); m = s.rolling(20).mean(); sd = s.rolling(20).std(ddof=0)
    bbw = ((4 * sd) / m).to_numpy(); expand = bbw > np.r_[np.nan, bbw[:-1]]
    # Donchian 20 of the PREVIOUS 20 bars
    dlo = pd.Series(l).rolling(20).min().shift(1).to_numpy(); dhi = pd.Series(h).rolling(20).max().shift(1).to_numpy()
    warm = np.arange(n) >= 60
    longok = warm & (c > md) & (st == 1) & (adx >= 25) & (rsi > 50) & expand
    shortok = warm & (c < md) & (st == -1) & (adx >= 25) & (rsi < 50) & expand
    return dict(o=o, h=h, l=l, c=c, atr=atr14, dlo=dlo, dhi=dhi, longok=longok, shortok=shortok)


def simulate(I, e, side):
    """enter at open[e]; returns (exit_index, R) or None if the data ends first."""
    o, h, l, c, atr = I["o"], I["h"], I["l"], I["c"], I["atr"]
    if e >= len(o) or not np.isfinite(atr[e - 1]) or atr[e - 1] <= 0: return None
    entry = o[e]; risk = 1.5 * atr[e - 1]; stop = entry - side * risk
    for i in range(e, len(o)):
        if (side > 0 and l[i] <= stop) or (side < 0 and h[i] >= stop):
            px = stop if (side > 0 and o[i] > stop) or (side < 0 and o[i] < stop) else o[i]   # gap through stop
            return i, (side * (px - entry) - FEE * (entry + px)) / risk
        brk = (side > 0 and c[i] < I["dlo"][i]) or (side < 0 and c[i] > I["dhi"][i])
        if brk and i + 1 < len(o):
            px = o[i + 1]
            return i + 1, (side * (px - entry) - FEE * (entry + px)) / risk
    return None


def run(bars, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        I = indicators(d); n = len(I["c"])
        sig = np.where(I["longok"], 1, np.where(I["shortok"], -1, 0))
        prev = np.r_[0, sig[:-1]]
        i, busy_until = 60, -1
        while i < n - 2:
            if sig[i] != 0 and prev[i] != sig[i] and i >= busy_until:
                res = simulate(I, i + 1, sig[i])
                if res is None: break
                xi, r = res
                cs = []
                for st in rg.integers(61, n - 2, n_ctrl):
                    rr = simulate(I, st, sig[i])
                    if rr is not None: cs.append(rr[1])
                rows.append((d.index[i + 1], coin, sig[i], r, np.mean(cs) if cs else np.nan, xi - i - 1))
                busy_until = xi; i = xi; continue
            i += 1
    return pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl", "bars"]).dropna().sort_values("ts")


def stats(df):
    ex = (df.r - df.ctrl).groupby(df.ts.dt.to_period("M")).mean()
    t = ex.mean() / (ex.std() / math.sqrt(len(ex))) if len(ex) > 2 and ex.std() > 0 else np.nan
    a, b = df[df.ts < SPLIT], df[df.ts >= SPLIT]
    return dict(n=len(df), avg=df.r.mean(), h1=a.r.mean(), h2=b.r.mean(), x1=(a.r - a.ctrl).mean(),
                x2=(b.r - b.ctrl).mean(), ctrl=df.ctrl.mean(), t=t, win=(df.r > 0).mean(), hold=df.bars.median())


def verdict(s, tmin=2.3):
    return bool(np.isfinite(s["t"]) and s["t"] >= tmin and s["x1"] > 0 and s["x2"] > 0 and s["h1"] > 0 and s["h2"] > 0)


def line(tag, s):
    return (f"  {tag:<10} {s['n']:5d} trades  avg {s['avg']:+.3f}R  halves {s['h1']:+.3f} / {s['h2']:+.3f}  random "
            f"{s['ctrl']:+.3f}R  excess {s['x1']:+.3f} / {s['x2']:+.3f}  t {s['t']:+.2f}  win {s['win']*100:.0f}%  "
            f"hold {s['hold']:.0f} bars  -> {'PASS' if verdict(s) else 'REJECT'}")


def fake(kind, rg, n=5000):
    idx = pd.date_range("2023-01-01", periods=n, freq="4h")
    r = rg.normal(0, 0.01, n) if kind == "walk" else \
        np.repeat(rg.choice([-1, 1], n // 200 + 1), 200)[:n] * 0.0025 + rg.normal(0, 0.01, n)
    c = 100 * np.exp(np.cumsum(r)); o = np.r_[100, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rg.normal(0, 0.003, n))); l = np.minimum(o, c) * (1 - np.abs(rg.normal(0, 0.003, n)))
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=1.0), index=idx)


def selftest():
    rg = np.random.default_rng(3); ok = True
    for kind, want in (("walk", False), ("trend", True)):
        s = stats(run({f"F{i}": fake(kind, rg) for i in range(25)}, np.random.default_rng(4)))
        print(line(f"fake {kind}", s), f"(want {'PASS' if want else 'REJECT'})"); ok &= verdict(s) == want
    print("  SELFTEST", "OK" if ok else "FAILED"); return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv: sys.exit(0 if selftest() else 1)
    for tf in ("1h", "4h", "8h", "1D"):
        bars, _ = D.load(tf)
        print(line(tf, stats(run(bars, np.random.default_rng(2028)))), flush=True)
