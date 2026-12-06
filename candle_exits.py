#!/usr/bin/env python3
"""
candle_exits.py -- Supertrend entries, candle-pattern exits only (6 Dec 2026).

Entry: Supertrend(10,3) flip -> long (up) / short (down) at that close. Run twice: Supertrend alone,
and Supertrend + Leviathan structure (swing 10) agreeing (the verified leg's entry).
Exit: ONLY a candle pattern against the trade -- no stop loss, no take profit. If no pattern prints,
the next opposite flip reverses the position (that flip is a new entry, not a stop).
Patterns, 24/7 crypto versions (no gaps needed); body = |c-o|, range = h-l, "big" = body above
its 20-bar median, "after a rise" = close[t-1] > close[t-4]. Bearish (exit longs); bullish mirrored:
  1 engulfing      prior green, this red, close below the prior open
  2 shooting star  body <= 1/3 range, upper wick >= 2x body, close in the lower third, after a rise
  3 hanging man    body <= 1/3 range, lower wick >= 2x body, upper wick <= 1/4 range, after a rise
  4 evening star   big green, then a body under half of it, then red closing below the green's midpoint
  5 dark cloud     prior green, this red closing below the prior body's midpoint but above its open
  6 harami         prior big green, this red with its body inside the prior body
  7 three crows    3 reds, each closing lower, each closing in the lower 30% of its range
  8 tweezer top    prior green, this red, highs within 0.1 ATR
  9 gravestone     body <= 10% of range, upper wick >= 70% of range
 10 marubozu       red, body >= 90% of range, range >= ATR
Cells: exits "engulfing only" and "any of the 10" are the two pre-registered groups (bar t > 2.4
over 2 groups x 2 entries x 2 timeframes = 8 cells). Each single pattern is shown for information;
a single pattern needs t > 3.0 to count. Baseline: Supertrend flip-to-flip (always in).
Timeframes 12h and daily, top 30 coins, 2023-26. Book, control, null as ms_lab.
USAGE  python3 -u candle_exits.py
"""
import numpy as np, pandas as pd
import ms_lab as M, hist_test as HT, setup_lab as S

NAMES = ["engulfing", "star/shooting", "hanging/hammer", "evening/morning star", "dark cloud/piercing",
         "harami", "3 crows/soldiers", "tweezer", "gravestone/dragonfly", "marubozu"]


def patterns(o, h, l, c):
    """returns (bear, bull): lists of 10 boolean arrays, known at the close of bar t."""
    T = len(c); A = S.atr14(h, l, c)
    body = np.abs(c - o); rng = np.maximum(h - l, 1e-12)
    up_w = h - np.maximum(o, c); dn_w = np.minimum(o, c) - l
    big = body > pd.Series(body).rolling(20, min_periods=10).median().to_numpy()
    sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
    o1, c1, h1, l1 = sh(o, 1), sh(c, 1), sh(h, 1), sh(l, 1)
    o2, c2 = sh(o, 2), sh(c, 2); big1, big2 = sh(big.astype(float), 1) > 0, sh(big.astype(float), 2) > 0
    body1, body2 = sh(body, 1), sh(body, 2)
    green, red = c > o, c < o; g1, r1 = c1 > o1, c1 < o1; g2, r2 = c2 > o2, c2 < o2
    rise, fall = c1 > sh(c, 4), c1 < sh(c, 4)
    with np.errstate(invalid="ignore"):
        bear = [
            g1 & red & (c < o1),
            (body <= rng / 3) & (up_w >= 2 * body) & (c <= l + rng / 3) & rise,
            (body <= rng / 3) & (dn_w >= 2 * body) & (up_w <= rng / 4) & rise,
            g2 & big2 & (body1 < 0.5 * body2) & red & (c < (o2 + c2) / 2),
            g1 & red & (c < (o1 + c1) / 2) & (c > o1),
            g1 & big1 & red & (o <= c1) & (c >= o1),
            red & r1 & (sh(c, 2) < sh(o, 2)) & (c < c1) & (c1 < c2) & ((c - l) <= 0.3 * rng)
                & ((c1 - l1) <= 0.3 * (h1 - l1)) & ((c2 - sh(l, 2)) <= 0.3 * (sh(h, 2) - sh(l, 2))),
            g1 & red & (np.abs(h - h1) <= 0.1 * A),
            (body <= 0.1 * rng) & (up_w >= 0.7 * rng),
            red & (body >= 0.9 * rng) & (rng >= A),
        ]
        bull = [
            r1 & green & (c > o1),
            (body <= rng / 3) & (dn_w >= 2 * body) & (c >= h - rng / 3) & fall,
            (body <= rng / 3) & (up_w >= 2 * body) & (dn_w <= rng / 4) & fall,
            r2 & big2 & (body1 < 0.5 * body2) & green & (c > (o2 + c2) / 2),
            r1 & green & (c > (o1 + c1) / 2) & (c < o1),
            r1 & big1 & green & (o >= c1) & (c <= o1),
            green & g1 & (sh(c, 2) > sh(o, 2)) & (c > c1) & (c1 > c2) & ((h - c) <= 0.3 * rng)
                & ((h1 - c1) <= 0.3 * (h1 - l1)) & ((sh(h, 2) - c2) <= 0.3 * (sh(h, 2) - sh(l, 2))),
            r1 & green & (np.abs(l - l1) <= 0.1 * A),
            (body <= 0.1 * rng) & (dn_w >= 0.7 * rng),
            green & (body >= 0.9 * rng) & (rng >= A),
        ]
    return [np.nan_to_num(b).astype(bool) for b in bear], [np.nan_to_num(b).astype(bool) for b in bull]


def build(entry, exit_set, o, h, l, c):
    st = HT.supertrend_dir(h, l, c).astype(float)
    if entry == "ST+MS":
        sdir, _, _ = M.leviathan(h, l, c, 10)
        sig = np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan)
    else:
        sig = st
    bear, bull = patterns(o, h, l, c)
    if exit_set == "flip":
        return sig
    idx = range(10) if exit_set == "any" else [int(exit_set)]
    bear_x = np.any([bear[i] for i in idx], axis=0); bull_x = np.any([bull[i] for i in idx], axis=0)
    pos = np.full(len(c), np.nan); cur = 0.0
    for t in range(1, len(c)):
        if not np.isfinite(sig[t]):
            continue
        if cur > 0 and bear_x[t]: cur = 0.0
        elif cur < 0 and bull_x[t]: cur = 0.0
        if np.isfinite(sig[t - 1]) and sig[t] != 0 and sig[t] != sig[t - 1]:
            cur = sig[t]                                  # new flip: enter / reverse
        pos[t] = cur
    return pos


_O = [None]


def ev(bars, entry, exit_set, rg):
    M.build = lambda k, h, l, c, n: build(entry, exit_set, _O[0], h, l, c)
    ss, cc, tr = [], [], 0
    for coin, d in bars.items():
        _O[0] = d["open"].to_numpy(float)
        s, c, t = M.evaluate({coin: d}, "x", 10, rg)
        ss.append(s.rename(coin)); cc.append(c.rename(coin)); tr += t
    return pd.concat(ss, axis=1).mean(axis=1), pd.concat(cc, axis=1).mean(axis=1), tr


def main():
    rg = np.random.default_rng(1010)
    for tf in ("12h", "1d"):
        bars = M.load(tf)
        # how often each pattern prints (per coin per year), as a sanity check
        o, h, l, c = (bars["ETH"][k].to_numpy(float) for k in ("open", "high", "low", "close")) if "ETH" in bars else \
                     (next(iter(bars.values()))[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        be, bu = patterns(o, h, l, c); yrs = len(c) / (2 * 365 if tf == "12h" else 365)
        print(f"\n== {tf} ==  prints per year on one coin (bear/bull): " +
              ", ".join(f"{NAMES[i].split('/')[0]} {be[i].sum()/yrs:.0f}/{bu[i].sum()/yrs:.0f}" for i in range(10)))
        for entry in ("ST", "ST+MS"):
            print(f"  -- entry: {entry} flip --")
            M.report(f"{entry} flip-to-flip (baseline)", *ev(bars, entry, "flip", rg), tmin=99)
            M.report(f"{entry} exit: engulfing only", *ev(bars, entry, "0", rg), tmin=2.4)
            M.report(f"{entry} exit: any of 10", *ev(bars, entry, "any", rg), tmin=2.4)
            for i in range(1, 10):
                M.report(f"   single: {NAMES[i]}", *ev(bars, entry, str(i), rg), tmin=3.0)
        if tf == "12h":
            print("  -- null (random-walk bars), ST entry --")
            for seed in (1, 2):
                fake = S.fake_world(bars, seed)
                for ex, nm in (("flip", "flip-to-flip"), ("0", "engulfing"), ("any", "any of 10")):
                    M.report(f"fake{seed} {nm}", *ev(fake, "ST", ex, rg), tmin=99)


if __name__ == "__main__":
    main()
