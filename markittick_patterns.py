#!/usr/bin/env python3
"""
markittick_patterns.py -- port of "Auto Pattern Detector Targets [MarkitTick]" (Pine v6) and a fair test
on 1h / 4h / 12h (8 Dec 2026).

PORT (default inputs): pivots 10/10 (strict highest/lowest of 21 bars, known 10 bars later); patterns in the
indicator's priority order -- double top/bottom, triple top/bottom, head & shoulders (+inverse), flag/pennant,
wedge, triangle, rectangle, cup & handle (+inverse); breakout = high/low beyond the pattern line +/- 1 ATR(14),
searched over the last 20 bars, oldest first; size >= max(0.5% of price, 1 ATR); stop = entry -/+ 25% of the
target distance (so 4:1 reward:risk); min R:R 1; cooldown 5 bars on the pattern's start bar; first 600 bars skipped.

THE INDICATOR'S ENTRY LOOKS AHEAD: its entry is the OPEN of the breakout candle, but the pattern can only be
detected after that candle broke out (and usually several bars later). So two versions are tested:
  AS DRAWN   enter at the breakout candle's open, as the chart shows (NOT tradable -- for comparison only)
  TRADABLE   enter at the next open after the bar the pattern is detected on; stop and target are the
             indicator's levels; skipped if the price is already past the target or stop at entry
Exits: stop or target, intrabar (stop first if one candle touches both), max 200 bars then exit at the close.
Fees 0.085% per side. Control: 20 random entries per trade, same coin, same side, same stop/target distances
in %, same max hold. Bar for TRADABLE: excess t > 2.3 (3 timeframes), both halves > 0, average R > 0.
Universe: the 25 liquid coins, 2023-26.
USAGE  python3 -u markittick_patterns.py
"""
import math, os
import numpy as np, pandas as pd
import v29_test as V, setup_lab as S

FEE = 0.00085
LB = 10                       # pivot lookback left = right
SCAN = max(1, LB) + 10        # breakout scan limit (bars)
MAX_HOLD = 200
D0 = pd.Timestamp("2023-01-01")


def load(tf):
    out = {}
    for f in sorted(os.listdir("oi_data")):
        coin = f.split("_oi_")[0]
        p = f"{V.PERP}/{coin}_1h.csv"
        if not os.path.exists(p):
            continue
        k = pd.read_csv(p); k.index = pd.to_datetime(k.open_time, unit="ms"); k = k.sort_index()
        k = k[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce").dropna()
        k = k[k.index >= D0 - pd.Timedelta(days=150 if tf != "1h" else 30)]
        if tf != "1h":
            k = k.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        out[coin] = k
    return out


def rma_atr(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc))); tr[0] = h[0] - l[0]
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()


class Det:
    """bar-by-bar port of the indicator's detection logic."""

    def __init__(self, o, h, l, c):
        self.o, self.h, self.l, self.c = o, h, l, c
        self.atr = rma_atr(h, l, c)
        self.PH, self.PL = [], []      # newest first: (price, index)

    # --- helpers (as in the Pine) ---
    @staticmethod
    def proj(x1, y1, x2, y2, x):
        return y1 if x2 == x1 else y1 + (y2 - y1) / (x2 - x1) * (x - x1)

    @staticmethod
    def near(v1, v2, tol):
        return abs(v1 - v2) <= ((v1 + v2) / 2) * tol

    def valid_size(self, t, height):
        return height > max(self.c[t] * 0.005, self.atr[t] * 1.0)

    def brk(self, t, x1, y1, x2, y2, up):
        """oldest bar in the last SCAN bars whose high (low) is beyond the line by 1 ATR; returns its index."""
        if x1 is None or x2 is None or not (np.isfinite(y1) and np.isfinite(y2)):
            return None
        m = 0.0 if x2 == x1 else (y2 - y1) / (x2 - x1)
        for i in range(SCAN, 0, -1):
            k = t - i
            if k < 0 or not np.isfinite(self.atr[k]):
                continue
            pr = y1 if x2 == x1 else y1 + m * (k - x1)
            if (self.h[k] > pr + self.atr[k]) if up else (self.l[k] < pr - self.atr[k]):
                return k
        return None

    def neck_at(self, a, b, bi):
        return a[0] if a[1] == b[1] else self.proj(a[1], a[0], b[1], b[0], bi)

    def finish(self, t, name, bull, b, tp, start):
        """entry = open of breakout bar (as the indicator); stop = 25% of target distance."""
        if b is None or b >= t:
            return None
        ep = self.o[b]
        if not (np.isfinite(ep) and np.isfinite(tp)):
            return None
        dist = abs(tp - ep)
        sp = ep - dist * 0.25 if bull else ep + dist * 0.25
        risk = abs(ep - sp)
        if risk == 0 or max(0.0, dist - ep * 0.000002) / risk < 1.0:
            return None
        return dict(name=name, bull=bull, b=b, entry=ep, stop=sp, target=tp, start=start)

    # --- patterns ---
    def double(self, t):
        PH, PL = self.PH, self.PL
        if len(PH) >= 2 and len(PL) >= 1:
            p1, p2, mid = PH[0], PH[1], PL[0]
            if p1[1] > mid[1] > p2[1] and self.near(p1[0], p2[0], 0.03):
                ht = (p1[0] + p2[0]) / 2 - mid[0]
                if self.valid_size(t, ht):
                    b = self.brk(t, mid[1], mid[0], t, mid[0], False)
                    r = self.finish(t, "Double Top", False, b, mid[0] - ht, p2[1]) if b is not None else None
                    if r: return r
        if len(PL) >= 2 and len(PH) >= 1:
            p1, p2, mid = PL[0], PL[1], PH[0]
            if p1[1] > mid[1] > p2[1] and self.near(p1[0], p2[0], 0.03):
                ht = mid[0] - (p1[0] + p2[0]) / 2
                if self.valid_size(t, ht):
                    b = self.brk(t, mid[1], mid[0], t, mid[0], True)
                    r = self.finish(t, "Double Bottom", True, b, mid[0] + ht, p2[1]) if b is not None else None
                    if r: return r
        return None

    def triple(self, t):
        PH, PL = self.PH, self.PL
        if len(PH) >= 3 and len(PL) >= 2:
            h1, h2, h3, l1, l2 = PH[0], PH[1], PH[2], PL[0], PL[1]
            if h1[1] > l1[1] > h2[1] > l2[1] > h3[1] and self.near(h1[0], h2[0], 0.03) and self.near(h2[0], h3[0], 0.03):
                ht = max(h1[0], h2[0], h3[0]) - min(l1[0], l2[0])
                if self.valid_size(t, ht):
                    b = self.brk(t, l2[1], l2[0], l1[1], l1[0], False)
                    if b is not None:
                        r = self.finish(t, "Triple Top", False, b, self.neck_at(l2, l1, b) - ht, h3[1])
                        if r: return r
        if len(PL) >= 3 and len(PH) >= 2:
            l1, l2, l3, h1, h2 = PL[0], PL[1], PL[2], PH[0], PH[1]
            if l1[1] > h1[1] > l2[1] > h2[1] > l3[1] and self.near(l1[0], l2[0], 0.03) and self.near(l2[0], l3[0], 0.03):
                neck = max(h1[0], h2[0]); ht = neck - min(l1[0], l2[0], l3[0])
                if self.valid_size(t, ht):
                    b = self.brk(t, h2[1], neck, h1[1], neck, True)
                    if b is not None:
                        r = self.finish(t, "Triple Bottom", True, b, neck + ht, l3[1])
                        if r: return r
        return None

    def hs(self, t):
        PH, PL = self.PH, self.PL
        if len(PH) >= 3 and len(PL) >= 2:
            rs, head, ls, nr, nl = PH[0], PH[1], PH[2], PL[0], PL[1]
            if rs[1] > nr[1] > head[1] > nl[1] > ls[1] and head[0] > rs[0] and head[0] > ls[0] and self.near(ls[0], rs[0], 0.10):
                ht = head[0] - (nr[0] + nl[0]) / 2
                if self.valid_size(t, ht):
                    b = self.brk(t, nl[1], nl[0], nr[1], nr[0], False)
                    if b is not None:
                        r = self.finish(t, "Head & Shoulders", False, b, self.neck_at(nl, nr, b) - ht, ls[1])
                        if r: return r
        if len(PL) >= 3 and len(PH) >= 2:
            rs, head, ls, nr, nl = PL[0], PL[1], PL[2], PH[0], PH[1]
            if rs[1] > nr[1] > head[1] > nl[1] > ls[1] and head[0] < rs[0] and head[0] < ls[0] and self.near(ls[0], rs[0], 0.10):
                ht = (nr[0] + nl[0]) / 2 - head[0]
                if self.valid_size(t, ht):
                    b = self.brk(t, nl[1], nl[0], nr[1], nr[0], True)
                    if b is not None:
                        r = self.finish(t, "Inv Head & Shoulders", True, b, self.neck_at(nl, nr, b) + ht, ls[1])
                        if r: return r
        return None

    def two_lines(self):
        h1, h2, l1, l2 = self.PH[0], self.PH[1], self.PL[0], self.PL[1]
        su = 0.0 if h1[1] == h2[1] else (h1[0] - h2[0]) / max(1, h1[1] - h2[1])
        sl = 0.0 if l1[1] == l2[1] else (l1[0] - l2[0]) / max(1, l1[1] - l2[1])
        return h1, h2, l1, l2, su, sl

    def flag(self, t):
        if not (len(self.PH) >= 2 and len(self.PL) >= 2):
            return None
        h1, h2, l1, l2, su, sl = self.two_lines()
        start = min(h2[1], l2[1]); n = min(200, t - start + 1)
        pole = self.h[t - n + 1:t + 1].max() - self.l[t - n + 1:t + 1].min()
        if not pole > self.atr[t] * 3:
            return None
        par = self.near(su, sl, 0.2)
        if su < 0 and sl < 0:
            b = self.brk(t, h2[1], h2[0], h1[1], h1[0], True)
            if b is not None:
                return self.finish(t, "Bull Flag" if par else "Bull Pennant", True, b, self.proj(h2[1], h2[0], h1[1], h1[0], b) + pole, h2[1])
        elif su > 0 and sl > 0:
            b = self.brk(t, l2[1], l2[0], l1[1], l1[0], False)
            if b is not None:
                return self.finish(t, "Bear Flag" if par else "Bear Pennant", False, b, self.proj(l2[1], l2[0], l1[1], l1[0], b) - pole, h2[1])
        return None

    def wedge(self, t):
        if not (len(self.PH) >= 2 and len(self.PL) >= 2):
            return None
        h1, h2, l1, l2, su, sl = self.two_lines()
        hnow = self.proj(h2[1], h2[0], h1[1], h1[0], t) - self.proj(l2[1], l2[0], l1[1], l1[0], t)
        if not hnow > 0:
            return None
        if su < 0 and sl < 0 and sl < su:
            b = self.brk(t, h2[1], h2[0], h1[1], h1[0], True)
            if b is not None:
                return self.finish(t, "Falling Wedge", True, b, h2[0], h2[1])
        elif su > 0 and sl > 0 and sl > su:
            b = self.brk(t, l2[1], l2[0], l1[1], l1[0], False)
            if b is not None:
                return self.finish(t, "Rising Wedge", False, b, l2[0], h2[1])
        return None

    def triangle(self, t):
        if not (len(self.PH) >= 2 and len(self.PL) >= 2):
            return None
        h1, h2, l1, l2, su, sl = self.two_lines()
        st = min(h2[1], l2[1])
        base = abs(self.proj(h2[1], h2[0], h1[1], h1[0], st) - self.proj(l2[1], l2[0], l1[1], l1[0], st))
        flat = self.c[t] * 0.0005
        conv = self.proj(h2[1], h2[0], h1[1], h1[0], t) > self.proj(l2[1], l2[0], l1[1], l1[0], t)
        if not (conv and self.valid_size(t, base)):
            return None
        if (su < 0 and sl > 0) or (abs(su) < flat and sl > 0):
            b = self.brk(t, h2[1], h2[0], h1[1], h1[0], True)
            if b is not None:
                r = self.finish(t, "Triangle (up)", True, b, self.proj(h2[1], h2[0], h1[1], h1[0], b) + base, h2[1])
                if r: return r
        if (su < 0 and sl > 0) or (su < 0 and abs(sl) < flat):
            b = self.brk(t, l2[1], l2[0], l1[1], l1[0], False)
            if b is not None:
                return self.finish(t, "Triangle (down)", False, b, self.proj(l2[1], l2[0], l1[1], l1[0], b) - base, h2[1])
        return None

    def rectangle(self, t):
        if not (len(self.PH) >= 2 and len(self.PL) >= 2):
            return None
        h1, h2, l1, l2, su, sl = self.two_lines()
        tol = self.atr[t] * 0.05
        if not (abs(su) < tol and abs(sl) < tol and self.near(su, sl, 0.5)):
            return None
        top, bot = (h1[0] + h2[0]) / 2, (l1[0] + l2[0]) / 2; ht = top - bot; st = min(h2[1], l2[1])
        if not self.valid_size(t, ht):
            return None
        b = self.brk(t, st, top, t, top, True)
        if b is not None:
            r = self.finish(t, "Rectangle (up)", True, b, top + ht, h2[1])
            if r: return r
        b = self.brk(t, st, bot, t, bot, False)
        if b is not None:
            return self.finish(t, "Rectangle (down)", False, b, bot - ht, h2[1])
        return None

    def cup(self, t):
        if not (len(self.PH) >= 2 and len(self.PL) >= 2):
            return None
        h_rim, h_left, l_handle, l_bot = self.PH[0], self.PH[1], self.PL[0], self.PL[1]
        if l_handle[1] > h_rim[1] > l_bot[1] > h_left[1] and self.near(h_rim[0], h_left[0], 0.10) and l_bot[0] < l_handle[0] < h_rim[0]:
            ch = h_rim[0] - l_bot[0]
            if self.valid_size(t, ch):
                b = self.brk(t, h_rim[1], h_rim[0], t, h_rim[0], True)
                if b is not None:
                    r = self.finish(t, "Cup & Handle", True, b, self.neck_at(h_left, h_rim, b) + ch, h_left[1])
                    if r: return r
        l_rim, l_left, h_handle, h_top = self.PL[0], self.PL[1], self.PH[0], self.PH[1]
        if h_handle[1] > l_rim[1] > h_top[1] > l_left[1] and self.near(l_rim[0], l_left[0], 0.10) and l_rim[0] < h_handle[0] < h_top[0]:
            ch = h_top[0] - l_rim[0]
            if self.valid_size(t, ch):
                b = self.brk(t, l_rim[1], l_rim[0], t, l_rim[0], False)
                if b is not None:
                    return self.finish(t, "Inv Cup & Handle", False, b, self.neck_at(l_left, l_rim, b) - ch, l_left[1])
        return None

    def run(self):
        """yields (detection bar t, pattern dict) for each NEW pattern (cooldown on start bar)."""
        h, l = self.h, self.l; n = len(self.c); frozen = None
        for t in range(2 * LB, n):
            k = t - LB
            win_h, win_l = h[k - LB:t + 1], l[k - LB:t + 1]
            if h[k] == win_h.max() and (win_h == h[k]).sum() == 1:
                self.PH.insert(0, (h[k], k)); del self.PH[500:]
            if l[k] == win_l.min() and (win_l == l[k]).sum() == 1:
                self.PL.insert(0, (l[k], k)); del self.PL[500:]
            if t <= 600 or not (len(self.PH) >= 2 and len(self.PL) >= 2) or not np.isfinite(self.atr[t]):
                continue
            res = None
            for f in (self.double, self.triple, self.hs, self.flag, self.wedge, self.triangle, self.rectangle, self.cup):
                res = f(t)
                if res:
                    break
            if res and (frozen is None or abs(res["start"] - frozen) > 5):
                frozen = res["start"]
                yield t, res


def simulate(o, h, l, c, i, bull, stop, target):
    """enter at open[i]; stop/target intrabar (stop first), max hold; returns R after fees or None."""
    side = 1 if bull else -1; e = o[i]
    if not np.isfinite(e):
        return None
    risk = (e - stop) * side
    if risk <= 0 or (target - e) * side <= 0:
        return None
    end = min(len(c) - 1, i + MAX_HOLD)
    for j in range(i, end + 1):
        if (l[j] <= stop) if bull else (h[j] >= stop):
            px = min(stop, o[j]) if bull else max(stop, o[j])
            return (px - e) * side / risk - 2 * FEE * e / risk
        if (h[j] >= target) if bull else (l[j] <= target):
            return (target - e) * side / risk - 2 * FEE * e / risk
    return (c[end] - e) * side / risk - 2 * FEE * e / risk


def run_tf(bars, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        n = len(c); busy = -1
        for t, p in Det(o, h, l, c).run():
            if d.index[t] < D0 or t + 1 >= n or t + 1 <= busy:
                continue
            drawn = simulate(o, h, l, c, p["b"], p["bull"], p["stop"], p["target"])
            tr = simulate(o, h, l, c, t + 1, p["bull"], p["stop"], p["target"])
            if tr is None:
                continue
            e = o[t + 1]; spct = abs(e - p["stop"]) / e; tpct = abs(p["target"] - e) / e; side = 1 if p["bull"] else -1
            ctl = []
            for s in rg.integers(600, n - 2, n_ctrl):
                es = o[s]
                r = simulate(o, h, l, c, s, p["bull"], es * (1 - side * spct), es * (1 + side * tpct))
                if r is not None:
                    ctl.append(r)
            busy = t + 1
            rows.append(dict(ts=d.index[t], coin=coin, name=p["name"], bull=p["bull"], drawn=drawn, r=tr,
                             ctrl=float(np.mean(ctl)) if ctl else np.nan, delay=t - p["b"]))
    return pd.DataFrame(rows).dropna(subset=["r", "ctrl"]).sort_values("ts")


def report(label, df, tmin=2.3):
    if len(df) < 30:
        print(f"  {label}: too few trades ({len(df)})"); return
    df = df.assign(x=df.r - df.ctrl)
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > tmin and h1 > 0 and h2 > 0 and df.r.mean() > 0
    dr = df.drawn.dropna()
    print(f"  {label:<10} {len(df):5d} trades  AS DRAWN avg {dr.mean():+.3f}R win {(dr>0).mean()*100:3.0f}%  |  TRADABLE avg {df.r.mean():+.3f}R"
          f" win {(df.r>0).mean()*100:3.0f}%  random {df.ctrl.mean():+.3f}R  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})"
          f"  halves {h1:+.3f} / {h2:+.3f}  median delay {df.delay.median():.0f} bars  {'PASS' if ok else 'REJECT'}")
    return df


def main():
    rg = np.random.default_rng(88)
    for tf in ("4h", "12h", "1h"):
        bars = load(tf)
        print(f"\n== {tf}, {len(bars)} coins, 2023-26 ==", flush=True)
        df = report(tf, run_tf(bars, rg))
        if df is not None:
            g = df.groupby("name").agg(n=("r", "size"), drawn=("drawn", "mean"), tradable=("r", "mean"), excess=("x", "mean"))
            print(g.round(3).sort_values("n", ascending=False).to_string())
        if tf == "4h":
            for seed in (1, 2):
                report(f"fake{seed}", run_tf(S.fake_world(bars, seed), rg), tmin=99)


if __name__ == "__main__":
    main()
