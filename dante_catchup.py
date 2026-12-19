"""dante_catchup.py -- PRE-REGISTERED (19 Dec 2026, committed before running). Dante's case (WLD): the 4h Supertrend flipped
up while the daily was still down (X, skipped), then the daily turned up, but with no new 4h flip there is no entry.
Test a CATCH-UP entry on the proven system (4h and 8h, new exit, same stop, fees, random control):
  C1  when the daily filter turns to agree with the chart Supertrend that ALREADY points that way (no fresh flip),
      enter at the next open, if no trade is open.
  C2  same, but only if the skipped flip was a real signal apart from the daily filter (volume > 1.5x) and happened
      within the last 12 candles (2 days on 4h, 4 days on 8h).
Normal flip entries are unchanged. 25 coins, 2023-26.
BAR (2 variants x 2 timeframes): adopt a variant only if its catch-up trades alone have avg R > 0 in both halves and
excess t > 2.0 on 4h, AND the whole system with it makes more total R than without, on 4h and 8h, with neither half
worse per trade by more than 0.02R. Then the never-seen 2019-23 check before use."""
import math
import numpy as np, pandas as pd
import dante_st_system as D
import dante_exit_test as X
D.simulate = X.VARIANTS["B no TP1, ST flip only"]


def run(bars, raw, tf, rg, mode, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        P = D.prep(d, raw[coin], tf); n = len(d); busy = -1; tr = P["tr"]; dl = P["daily"]
        last_skip = -10 ** 9; skip_side = 0
        for i in range(21, n - 2):
            flip = tr[i] != tr[i - 1] and tr[i] != 0 and tr[i - 1] != 0
            volok = np.isfinite(P["vavg"][i]) and P["v"][i] > 1.5 * P["vavg"][i]
            kind = None
            if flip:
                side = int(tr[i])
                if np.isfinite(dl[i]) and dl[i] == side and volok:
                    kind = "flip"
                elif volok:
                    last_skip, skip_side = i, side
            if kind is None and mode and not flip and tr[i] != 0 and np.isfinite(dl[i]) and np.isfinite(dl[i - 1]) \
                    and dl[i] == tr[i] and dl[i - 1] != tr[i]:
                side = int(tr[i])
                if mode == "C1" or (skip_side == side and i - last_skip <= 12):
                    kind = "catch"
            if kind is None or i <= busy:
                continue
            stop0 = D.stop_from_line(P, i, side)
            if not np.isfinite(stop0):
                continue
            res = D.simulate(P, i, side, stop0)
            if res is None:
                continue
            r, busy = res
            pct = abs(P["o"][i + 1] - stop0) / P["o"][i + 1]; ctl = []
            for s in rg.integers(30, n - 50, n_ctrl):
                cr = D.simulate(P, s, side, P["o"][s + 1] * (1 - side * pct))
                if cr is not None: ctl.append(cr[0])
            rows.append((d.index[i], coin, side, r, float(np.mean(ctl)) if ctl else np.nan, kind))
    return pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl", "kind"]).dropna().sort_values("ts")


def stats(df, split):
    if not len(df): return None
    m = (df.r - df.ctrl).groupby(df.ts.dt.to_period("M")).mean(); t = m.mean() / (m.std() / math.sqrt(len(m))) if len(m) > 2 else 0
    return df.r.mean(), df[df.ts < split].r.mean(), df[df.ts >= split].r.mean(), len(df), df.r.sum(), t


if __name__ == "__main__":
    out = {}
    for tf in ("4h", "8h"):
        bars, raw = D.load(tf); print(f"\n== {tf} ==", flush=True); base = None
        for mode in (None, "C1", "C2"):
            df = run(bars, raw, tf, np.random.default_rng(2026), mode)
            split = df.ts.sort_values().iloc[len(df) // 2] if base is None else base
            base = split if base is None else base
            a = stats(df, base); c = stats(df[df.kind == "catch"], base)
            out[(tf, mode)] = (a, c)
            print(f"  {mode or 'current':<8} all: {a[3]:5d} trades avg {a[0]:+.3f}R halves {a[1]:+.3f} / {a[2]:+.3f} total {a[4]:+.0f}R t {a[5]:+.2f}"
                  + (f" | catch-up only: {c[3]} trades avg {c[0]:+.3f}R halves {c[1]:+.3f} / {c[2]:+.3f} t {c[5]:+.2f}" if c else ""), flush=True)
    print("\n  PRE-REGISTERED VERDICT")
    for mode in ("C1", "C2"):
        ok = True
        c4 = out[("4h", mode)][1]
        ok &= c4 is not None and c4[1] > 0 and c4[2] > 0 and c4[5] > 2.0
        for tf in ("4h", "8h"):
            a, b = out[(tf, mode)][0], out[(tf, None)][0]
            ok &= a[4] > b[4] and a[1] >= b[1] - 0.02 and a[2] >= b[2] - 0.02
        print(f"    {mode}: {'PASS -> 2019-23 check' if ok else 'REJECT'}")
