"""dante_retest.py -- PRE-REGISTERED (1 Jan 2027, committed before any real-data run): RETEST ENTRIES for Dante's
proven Supertrend system (4h and 8h, daily filter, volume > 1.5x, line stop, exit on the ST flip = "new exit").
Dante: "when the buy happens it marks the high" -> instead of buying the next open, wait for a pullback.

SAME signals as the live system. After a signal on bar i, wait up to 6 bars for the retest. The trade is cancelled if
the Supertrend flips back first, or if the fill would be at or beyond the stop.
  A0  immediate: next open (the live system, baseline)
  R1  Supertrend line retest: limit at the ST line + 0.5 ATR (long; mirrored for shorts), set from the prior bar
  R2  EMA 20 retest: limit at the prior bar's EMA 20
  R3  price pullback: limit 1 ATR below the signal close (~3-6% on 4h, a fixed "price %" scaled per coin)
  R4  RSI(14) cools off: first close with RSI < 50 (long) / > 50 (short) while the ST still agrees -> next open
Limit fills: filled at the limit (or the open if it gapped through) when the bar trades through it. On the fill bar,
if the stop is also touched, assume the stop hit (worst case). Stop = the ST line stop at the time of the fill. Then
the same new exit. Fees 0.085%/side. R is per trade's own stop (each trade risks the same % of the account).
BAR (4 variants): replace A0 only if total R AND avg R beat A0 in BOTH halves (split 2025-01-05) on 4h AND 8h.
  Then the never-seen 2019-23 data. Also printed: signals that never retested, and what A0 made on those.
DATA  25 coins (dante_st_system.load), 2023-26.  USAGE  python3 dante_retest.py
"""
import sys
import numpy as np, pandas as pd
import dante_st_system as D
import dante_exit_test as X

SPLIT = pd.Timestamp("2025-01-05")
WAIT = 6
D.simulate = X.VARIANTS["B no TP1, ST flip only"]


def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rsi(c, n=14):
    ch = np.diff(c, prepend=c[0])
    up = pd.Series(np.where(ch > 0, ch, 0.0)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    dn = pd.Series(np.where(ch < 0, -ch, 0.0)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 - 100 / (1 + up / dn)
    return np.where(dn == 0, 100.0, r)


def atr(P, n=10):
    h, l, c = P["h"], P["l"], P["c"]; pc = np.r_[c[0], c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def sim_from(P, f, e, side, stop):
    """new exit (line stop, exit next open on the ST flip) from a fill at price e on bar f. Returns (R, exit bar)."""
    o, h, l, c = P["o"], P["h"], P["l"], P["c"]; n = len(c)
    risk = (e - stop) * side
    if not (np.isfinite(e) and np.isfinite(stop) and risk > 0): return None
    if (l[f] <= stop) if side > 0 else (h[f] >= stop):                       # worst case on the fill bar
        return (side * (stop - e) - 2 * D.SIDE_FEE * e) / risk, f
    nxt = False
    ns = D.stop_from_line(P, f, side)
    if np.isfinite(ns) and P["tr"][f] == side: stop = max(stop, ns) if side > 0 else min(stop, ns)
    if P["tr"][f] == -side: nxt = True
    for j in range(f + 1, n):
        if nxt: return (side * (o[j] - e) - 2 * D.SIDE_FEE * e) / risk, j
        if (l[j] <= stop) if side > 0 else (h[j] >= stop):
            px = min(stop, o[j]) if side > 0 else max(stop, o[j])
            return (side * (px - e) - 2 * D.SIDE_FEE * e) / risk, j
        ns = D.stop_from_line(P, j, side)
        if np.isfinite(ns) and P["tr"][j] == side: stop = max(stop, ns) if side > 0 else min(stop, ns)
        if P["tr"][j] == -side: nxt = True
    return (side * (c[n - 1] - e) - 2 * D.SIDE_FEE * e) / risk, n - 1


def entry(P, i, side, kind, A, E20, RS):
    """returns (fill bar, fill price) or None (no retest / cancelled)."""
    o, h, l, c, tr = P["o"], P["h"], P["l"], P["c"], P["tr"]; n = len(c)
    if kind == "A0":
        return (i + 1, o[i + 1]) if i + 1 < n else None
    for j in range(i + 1, min(n - 1, i + 1 + WAIT)):
        if tr[j - 1] != side: return None                                     # ST flipped back: cancel
        if kind == "R4":
            if (RS[j - 1] < 50) if side > 0 else (RS[j - 1] > 50):
                return j, o[j]
            continue
        line = P["fl"][j - 1] if side > 0 else P["fu"][j - 1]
        if kind == "R1": lim = line + side * 0.5 * A[j - 1]
        elif kind == "R2": lim = E20[j - 1]
        else: lim = c[i] - side * 1.0 * A[i]
        if not np.isfinite(lim): continue
        if (l[j] <= lim) if side > 0 else (h[j] >= lim):
            return j, (min(o[j], lim) if side > 0 else max(o[j], lim))
    return None


def run(bars, raw, tf):
    rows = []
    for coin, d in bars.items():
        P = D.prep(d, raw[coin], tf); n = len(d); tr = P["tr"]
        A, E20, RS = P["A"], ema(P["c"], 20), rsi(P["c"])              # ATR(10) as the live system uses
        busy = {k: -1 for k in ("A0", "R1", "R2", "R3", "R4")}
        for i in range(21, n - 2):
            if tr[i] == tr[i - 1] or tr[i] == 0 or tr[i - 1] == 0: continue
            side = int(tr[i])
            if not (np.isfinite(P["daily"][i]) and P["daily"][i] == side): continue
            if not (np.isfinite(P["vavg"][i]) and P["v"][i] > 1.5 * P["vavg"][i]): continue
            for k in busy:
                if i <= busy[k]: continue
                en = entry(P, i, side, k, A, E20, RS)
                if en is None:
                    rows.append((d.index[i], coin, side, k, np.nan, False)); continue
                f, e = en
                stop = D.stop_from_line(P, f - 1, side) if k != "A0" else D.stop_from_line(P, i, side)
                res = sim_from(P, f, e, side, stop)
                if res is None:
                    rows.append((d.index[i], coin, side, k, np.nan, False)); continue
                r, busy[k] = res
                rows.append((d.index[i], coin, side, k, r, True))
    return pd.DataFrame(rows, columns=["ts", "coin", "side", "kind", "r", "filled"])


def main():
    names = {"A0": "A0 immediate (live)", "R1": "R1 ST line retest", "R2": "R2 EMA 20 retest",
             "R3": "R3 pullback 1 ATR", "R4": "R4 RSI cools to 50"}
    res = {}
    for tf in ("4h", "8h"):
        bars, raw = D.load(tf)
        df = run(bars, raw, tf)
        a0 = df[(df.kind == "A0") & df.filled].set_index(["ts", "coin"]).r
        print(f"\n== {tf}: {len(bars)} coins, 2023-26, new exit, wait up to {WAIT} bars ==")
        for k, nm in names.items():
            x = df[df.kind == k]; f = x[x.filled]
            h1, h2 = f[f.ts < SPLIT], f[f.ts >= SPLIT]
            res[(tf, k)] = dict(t1=h1.r.sum(), t2=h2.r.sum(), a1=h1.r.mean(), a2=h2.r.mean())
            miss = x[~x.filled].set_index(["ts", "coin"]).index
            missed_a0 = a0.reindex(miss).dropna()
            print(f"  {nm:<22} {len(f):4d} trades  avg {f.r.mean():+.3f}R  halves {h1.r.mean():+.3f} / {h2.r.mean():+.3f}  "
                  f"total {f.r.sum():+6.1f}R ({h1.r.sum():+.1f} / {h2.r.sum():+.1f})  win {100*(f.r > 0).mean():.0f}%"
                  + (f"  | no retest {len(miss)}: A0 made {missed_a0.sum():+.1f}R on them ({missed_a0.mean():+.3f}R each)"
                     if k != "A0" and len(missed_a0) else ""), flush=True)
    win = [k for k in ("R1", "R2", "R3", "R4") if all(
        res[(tf, k)]["t1"] > res[(tf, "A0")]["t1"] and res[(tf, k)]["t2"] > res[(tf, "A0")]["t2"] and
        res[(tf, k)]["a1"] > res[(tf, "A0")]["a1"] and res[(tf, k)]["a2"] > res[(tf, "A0")]["a2"] for tf in ("4h", "8h"))]
    print("\n  PRE-REGISTERED (total AND avg R beat A0 in both halves on 4h AND 8h): "
          + (", ".join(names[k] for k in win) + " -> 2019-23 check" if win else "NONE pass"))


if __name__ == "__main__":
    main()
