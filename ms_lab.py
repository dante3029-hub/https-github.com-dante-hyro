#!/usr/bin/env python3
"""
ms_lab.py -- Leviathan "Market Structure" (Pine v5) port + Dante's chop filters (6 Dec 2026).

Port (faithful to the Pine he pasted):
  pivots   ta.pivothigh/pivotlow(swingSize, swingSize): bar k is a pivot high if its high is above
           the swingSize bars to the left and not below the swingSize bars to the right; known only
           at bar k + swingSize (no lookahead).
  HH/LH    new pivot high >= previous pivot high -> HH else LH; lows: >= previous -> HL else LL
  BOS      'Candle Close': close > last pivot high while it is still active -> bullish BOS
           (level then inactive); close < last pivot low -> bearish BOS.
           Structure direction = side of the most recent BOS (a CHoCH is just the first BOS
           against the previous one, so direction already captures it).

Variants, fixed before the run (long and short, mirrored):
  MS       structure direction alone, always in
  ST+MS    Supertrend(10,3) direction AND structure direction agree, else flat  (= the leg in the book)
  ST+MS+HL as ST+MS, but a new position only opens once a HL (long) / LH (short) pivot is
           CONFIRMED after the Supertrend flip; held until Supertrend or structure turns
  ST+MS+ATR as ST+MS, new entries only while ATR14/price is above its own 200-bar median
           (higher volatility = less chop); an open position is kept until the normal exit
  swing sizes 5, 10, 20 (Leviathan default 20); timeframes daily and 4h; top 30 coins, 2023-26

Book: each coin sized by 1/trailing 30-bar volatility, equal across coins, fees 0.085% per side
on every change of position.
Control: the same position series circularly shifted (20 draws) -- same time in the market,
same number of trades, wrong timing. Bar: excess t > 2.6 (24 cells), both halves > 0, Sharpe > 0.
Null: fake_world random-walk bars for the daily swing-10 cells.

USAGE  python3 -u ms_lab.py [1d|4h|12h ...]
"""
import math, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import event_audit as EA, short_risk as SR, fvg_revisit as FV, hist_test as HT, setup_lab as S

SIDE_FEE = 0.00085
D0 = pd.Timestamp("2023-01-01")


# ---------------------------------------------------------------- Leviathan port
def leviathan(h, l, c, n):
    """Returns (structure_dir, hl_event, lh_event) arrays aligned to bars; all known at bar close."""
    T = len(c)
    sdir = np.full(T, np.nan); hl_ev = np.zeros(T, bool); lh_ev = np.zeros(T, bool)
    prev_hi = prev_lo = np.nan; hi_act = lo_act = False; d = np.nan
    for t in range(2 * n, T):
        k = t - n                                          # candidate pivot bar, confirmed now
        left_h, right_h = h[k - n:k], h[k + 1:t + 1]
        if h[k] > left_h.max() and h[k] >= right_h.max():
            if np.isfinite(prev_hi) and h[k] < prev_hi:
                lh_ev[t] = True
            prev_hi = h[k]; hi_act = True
        left_l, right_l = l[k - n:k], l[k + 1:t + 1]
        if l[k] < left_l.min() and l[k] <= right_l.min():
            if np.isfinite(prev_lo) and l[k] >= prev_lo:
                hl_ev[t] = True
            prev_lo = l[k]; lo_act = True
        if hi_act and c[t] > prev_hi:
            d = 1.0; hi_act = False
        if lo_act and c[t] < prev_lo:
            d = -1.0; lo_act = False
        sdir[t] = d
    return sdir, hl_ev, lh_ev


def atr_ok(h, l, c):
    a = S.atr14(h, l, c) / c
    med = pd.Series(a).rolling(200, min_periods=100).median().to_numpy()
    return a > med


# ---------------------------------------------------------------- variants -> target position at bar close
def build(kind, h, l, c, n):
    sdir, hl_ev, lh_ev = leviathan(h, l, c, n)
    if kind == "MS":
        return sdir
    st = HT.supertrend_dir(h, l, c).astype(float)
    agree = np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan)
    if kind == "ST+MS":
        return agree
    ok = atr_ok(h, l, c) if kind == "ST+MS+ATR" else None
    pos = np.full(len(c), np.nan); cur = 0.0; armed_since = -1
    for t in range(1, len(c)):
        if not np.isfinite(agree[t]):
            continue
        if t > 0 and np.isfinite(st[t - 1]) and st[t] != st[t - 1]:
            armed_since = t                                # Supertrend flip: wait for structure confirmation
        if cur != 0 and agree[t] != cur:
            cur = 0.0                                      # Supertrend or structure turned: exit
        if cur == 0 and agree[t] != 0:
            side = agree[t]
            if kind == "ST+MS+HL":
                if armed_since >= 0 and ((side > 0 and hl_ev[t]) or (side < 0 and lh_ev[t])):
                    cur = side
            else:                                          # ST+MS+ATR
                if ok[t]:
                    cur = side
        pos[t] = cur
    return pos


# ---------------------------------------------------------------- book + control
def coin_pnl(d, pos):
    """pos known at close t, held over bar t+1."""
    r = d.close.pct_change()
    p = pd.Series(pos, index=d.index).shift(1)
    vol = r.rolling(30, min_periods=20).std().shift(1)
    w = (p / vol).replace([np.inf, -np.inf], np.nan)
    w = w / 100.0                                          # scale only; Sharpe is unaffected
    return w * r - w.diff().abs().fillna(0) * SIDE_FEE, p


def evaluate(bars, kind, n, rg, n_ctrl=20):
    sig, ctl, trades = {}, {}, 0
    for coin, d in bars.items():
        h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
        pos = build(kind, h, l, c, n)
        s, p = coin_pnl(d, pos)
        sig[coin] = s
        trades += int((p.diff().abs() > 0).sum())
        v = np.where(np.isfinite(pos))[0]
        if len(v) < 100:
            continue
        draws = []
        for k in rg.integers(len(v) // 10, len(v) - len(v) // 10, n_ctrl):
            sh = np.full(len(pos), np.nan); sh[v] = np.roll(pos[v], k)
            draws.append(coin_pnl(d, sh)[0])
        ctl[coin] = pd.concat(draws, axis=1).mean(axis=1)
    s = pd.DataFrame(sig).resample("D").sum().mean(axis=1)
    c = pd.DataFrame(ctl).resample("D").sum().mean(axis=1)
    keep = s.index >= s.index[0] + pd.Timedelta(days=60)
    return s[keep], c[keep], trades


def report(label, s, c, trades, tmin=2.6):
    x = s - c
    mo = x.groupby(x.index.to_period("M")).sum()
    t = mo.mean() / (mo.std(ddof=1) / math.sqrt(len(mo)))
    sr = lambda y: y.mean() / y.std() * math.sqrt(365) if y.std() > 0 else 0.0
    mid = s.index[len(s) // 2]
    h1, h2 = sr(s[s.index < mid]), sr(s[s.index >= mid])
    xh1, xh2 = x[x.index < mid].mean(), x[x.index >= mid].mean()
    eq = (1 + s / s.std() * 0.15 / math.sqrt(365)).cumprod()
    ok = t > tmin and xh1 > 0 and xh2 > 0 and sr(s) > 0
    print(f"  {label:<26} Sharpe {sr(s):+.2f} (halves {h1:+.2f} / {h2:+.2f})  random timing {sr(c):+.2f}"
          f"  excess t {t:+.2f} ({int((mo>0).sum())}/{len(mo)})  trades {trades:5d}  DD@15%vol {(eq/eq.cummax()-1).min()*100:4.0f}%"
          f"  {'PASS' if ok else 'REJECT'}")
    return sr(s)


def load(tf):
    out = {}
    for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
        d = EA.load_bars(coin, 1)
        d = d[d.index >= D0].resample({"1d": "1D", "4h": "4h", "12h": "12h"}[tf]).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        if len(d) > 300:
            out[coin] = d
    return out


def main():
    import sys
    rg = np.random.default_rng(20)
    kinds = ["MS", "ST+MS", "ST+MS+HL", "ST+MS+ATR"]
    tfs = sys.argv[1:] or ["1d", "4h"]
    for tf in tfs:
        bars = load(tf)
        print(f"\n== {tf}, {len(bars)} coins, 2023-26 ==")
        for n in (5, 10, 20):
            for k in kinds:
                report(f"{k} swing {n}", *evaluate(bars, k, n, rg))
            print()
    if sys.argv[1:]:
        tf = tfs[0]
    else:
        tf = "1d"
    print(f"== null: random-walk bars, {tf}, swing 10 ==")
    daily = load(tf)
    for seed in (1, 2):
        fake = S.fake_world(daily, seed)
        for k in kinds:
            report(f"fake{seed} {k}", *evaluate(fake, k, 10, rg))


if __name__ == "__main__":
    main()
