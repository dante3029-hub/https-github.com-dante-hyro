#!/usr/bin/env python3
"""
pattern_cvd_hist.py -- MarkitTick chart patterns + CVD confirmation on 12h, on data never seen:
Binance USDT-M futures Sep 2019 -> Jan 2023 (dead coins included). Self-contained: numpy + pandas only.
Downloads 12h klines (with taker-buy volume) to ~/binance_hist (12h files from earlier runs are reused only
if they already hold the taker-buy column; otherwise they are re-downloaded into a separate folder).

PRE-REGISTERED (8 Dec 2026, before any 2019-23 result), identical to pattern_flow.py 12h '+ CVD':
  entry  a MarkitTick pattern is detected (faithful port, default inputs) AND the detection bar's taker
         buy-minus-sell volume agrees with the pattern's side; enter at the next 12h open
  exit   initial stop 1.5 ATR(14), no target, 3 ATR trailing stop from the best close, max 200 bars;
         stops intrabar; 0.085% per side
  bar    excess over random entries (same coin, side, exit) t > 2.0, positive in both halves
         (H1 Sep 2019 - Jun 2021, H2 Jul 2021 - Jan 2023), average R > 0. Unfiltered patterns shown for info.
USAGE  python3 pattern_cvd_hist.py [--null]     |  python3 pattern_cvd_hist.py --selftest
"""
import io, math, os, sys, time, urllib.error, urllib.request, zipfile
from datetime import date
import numpy as np, pandas as pd

BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
CACHE = os.path.expanduser("~/binance_hist/k12_taker")
START, END = date(2019, 9, 1), date(2023, 1, 31)
SPLIT = pd.Timestamp("2021-07-01")
TF = "12h"
FEE = 0.00085
LB = 10
SCAN = max(1, LB) + 10
MAX_HOLD = 200
D0 = pd.Timestamp("2019-09-01")
SYMBOLS = """BTC ETH BNB XRP ADA DOGE SOL DOT AVAX MATIC LINK LTC BCH TRX ETC XLM ATOM
FIL UNI AAVE SUSHI EOS XTZ THETA VET ALGO NEAR FTM SAND MANA AXS LUNA FTT SRM CHZ ENJ
ZEC DASH XMR COMP SNX 1INCH CRV GRT ICP EGLD KSM WAVES ONE ZIL NEO IOTA QTUM ONT BAT
OMG RUNE KAVA ALPHA""".split()

def months():
    y, m = START.year, START.month
    while (y, m) <= (END.year, END.month):
        yield f"{y}-{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


def fetch(url, dest, tries=4):
    if os.path.exists(dest) or os.path.exists(dest + ".404"):
        return os.path.exists(dest)
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            with open(dest + ".part", "wb") as f:
                f.write(data)
            os.replace(dest + ".part", dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                open(dest + ".404", "w").close()
                return False
            print(f"  HTTP {e.code} {url} (try {k+1})", flush=True)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"  network error {url}: {e} (try {k+1})", flush=True)
        time.sleep(2 * (k + 1))
    return False



def load():
    os.makedirs(CACHE, exist_ok=True)
    bars = {}
    for i, s in enumerate(SYMBOLS):
        sym, parts = f"{s}USDT", []
        for ym in months():
            p = os.path.join(CACHE, f"{sym}-{TF}-{ym}.zip")
            if not fetch(f"{BASE}/{sym}/{TF}/{sym}-{TF}-{ym}.zip", p):
                continue
            try:
                with zipfile.ZipFile(p) as z:
                    raw = z.read(z.namelist()[0])
                df = pd.read_csv(io.BytesIO(raw), header=None)
                if not str(df.iloc[0, 0]).replace(".", "").isdigit():
                    df = df.iloc[1:]
                df = df.iloc[:, [0, 1, 2, 3, 4, 5, 9]]
                df.columns = ["t", "open", "high", "low", "close", "volume", "taker_buy"]
                parts.append(df)
            except Exception as e:
                print(f"  bad file {p}: {e}", flush=True)
        if not parts:
            continue
        d = pd.concat(parts).astype(float)
        d.index = pd.to_datetime(d.t.astype("int64"), unit="ms"); d = d[~d.index.duplicated()].sort_index()
        d = d[["open", "high", "low", "close", "volume", "taker_buy"]]
        d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
        if len(d) > 700:
            bars[s] = d
        print(f"  {i+1}/{len(SYMBOLS)} {s}: {len(d)} bars", flush=True)
    return bars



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


def sim(o, h, l, c, A, i, bull, kind, ind_stop=None, ind_tp=None):
    side = 1 if bull else -1; e = o[i]; a = A[i - 1]
    if not (np.isfinite(e) and np.isfinite(a) and a > 0):
        return None
    if kind == "X1":
        stop, tp = ind_stop, e + side * 2 * a
    elif kind == "X2":
        stop, tp = e - side * a, e + side * 2 * a
    elif kind == "X3":
        stop, tp = e - side * 1.5 * a, None
    else:
        stop, tp = ind_stop, ind_tp
    if stop is None or (e - stop) * side <= 0 or (tp is not None and (tp - e) * side <= 0):
        return None
    risk = (e - stop) * side; best = e; end = min(len(c) - 1, i + MAX_HOLD)
    for j in range(i, end + 1):
        if (l[j] <= stop) if bull else (h[j] >= stop):
            px = min(stop, o[j]) if bull else max(stop, o[j])
            return (px - e) * side / risk - 2 * FEE * e / risk
        if tp is not None and ((h[j] >= tp) if bull else (l[j] <= tp)):
            return (tp - e) * side / risk - 2 * FEE * e / risk
        if kind == "X3":
            best = max(best, c[j]) if bull else min(best, c[j])
            stop = max(stop, best - 3 * A[j]) if bull else min(stop, best + 3 * A[j])
    return (c[end] - e) * side / risk - 2 * FEE * e / risk

def run(bars, use_cvd, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        delta = (2 * d.taker_buy - d.volume).to_numpy(float)
        A = rma_atr(h, l, c); n = len(c); busy = -1
        for t, p in Det(o, h, l, c).run():
            if t + 1 >= n or t + 1 <= busy:
                continue
            side = 1 if p["bull"] else -1
            if use_cvd and np.sign(delta[t]) != side:
                continue
            r = sim(o, h, l, c, A, t + 1, p["bull"], "X3")
            if r is None:
                continue
            ctl = [x for x in (sim(o, h, l, c, A, s, p["bull"], "X3") for s in rg.integers(min(600, n - 3), n - 2, n_ctrl)) if x is not None]
            busy = t + 1
            rows.append(dict(ts=d.index[t], r=r, ctrl=np.mean(ctl) if ctl else np.nan))
    return pd.DataFrame(rows).dropna().sort_values("ts") if rows else pd.DataFrame(columns=["ts", "r", "ctrl"])


def report(label, df, primary):
    if len(df) < 30:
        print(f"  {label}: too few trades ({len(df)})"); return
    df = df.assign(x=df.r - df.ctrl)
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    h1, h2 = df.x[df.ts < SPLIT].mean(), df.x[df.ts >= SPLIT].mean()
    ok = t > 2.0 and h1 > 0 and h2 > 0 and df.r.mean() > 0
    tag = ("PASS" if ok else "REJECT") if primary else "(info)"
    yrs = df.groupby(df.ts.dt.year).r.mean().round(3).to_dict()
    print(f"  {label:<34}{len(df):5d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R"
          f"  excess {df.x.mean():+.3f}R  t {t:+.2f} ({int((m>0).sum())}/{len(m)})  halves {h1:+.3f} / {h2:+.3f}  by year {yrs}  {tag}", flush=True)


def fake_world(real, seed):
    g = np.random.default_rng(seed); out = {}
    for coin, d in real.items():
        n = len(d); sig = np.log(d.close).diff().std()
        tick = 100 * np.exp(np.cumsum(g.normal(0, sig / math.sqrt(12), n * 12 + 1)))
        seg = np.lib.stride_tricks.sliding_window_view(tick, 13)[::12][:n]
        out[coin] = pd.DataFrame({"open": seg[:, 0], "high": seg.max(axis=1), "low": seg.min(axis=1), "close": seg[:, -1],
                                  "volume": d["volume"].to_numpy(), "taker_buy": d["taker_buy"].to_numpy()}, index=d.index)
    return out


def main():
    rg = np.random.default_rng(1912)
    if "--selftest" in sys.argv:
        idx = pd.date_range("2019-09-01", "2023-01-31", freq="12h"); base = {}
        for i in range(6):
            g = np.random.default_rng(i); v = g.lognormal(10, 0.5, len(idx))
            base[f"C{i}"] = pd.DataFrame({"close": np.exp(g.normal(0, 0.03, len(idx)).cumsum()) * 100, "volume": v,
                                          "taker_buy": v * g.uniform(0.3, 0.7, len(idx))}, index=idx)
        fk = fake_world(base, 1)
        print("selftest on random-walk 12h bars (expect no edge, no crash):")
        report("fake patterns + CVD", run(fk, True, rg), False); report("fake patterns", run(fk, False, rg), False)
        return
    print(f"Downloading / loading {TF} Binance futures (with taker volume) {START} -> {END} into {CACHE} ...", flush=True)
    bars = load()
    print(f"\n{len(bars)} coins loaded (dead coins included)\n")
    print("== MarkitTick patterns, 12h, 1.5 ATR stop + 3 ATR trail, 2019-23 (never seen) ==")
    report("patterns + CVD (PRIMARY)", run(bars, True, rg), True)
    report("patterns, no filter", run(bars, False, rg), False)
    if "--null" in sys.argv:
        print("\n== null: random-walk prices, real volume and taker flow ==")
        for seed in (1, 2):
            fk = fake_world(bars, seed)
            report(f"fake{seed} patterns + CVD", run(fk, True, rg), False)


if __name__ == "__main__":
    main()
