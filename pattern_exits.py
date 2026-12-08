#!/usr/bin/env python3
"""pattern_exits.py -- MarkitTick patterns, tradable entry (next open after detection), 4 exits fixed before the
run (8 Dec 2026):
  X1 indicator stop + take profit at +2 ATR(14)
  X2 stop 1 ATR, target 2 ATR (2:1)
  X3 initial stop 1.5 ATR, no target, 3 ATR trailing stop from the best close (let winners run)
  X4 the indicator's own stop and measured-move target (reference)
All: intrabar stop/target (stop first), max 200 bars, 0.085%/side fees; R = return / initial risk.
Control: 20 random entries per trade, same coin, side and exit. Cells 4 exits x 3 timeframes = 12 -> bar t > 2.6,
both halves > 0, average R > 0. USAGE python3 -u pattern_exits.py"""
import math, numpy as np, pandas as pd
import markittick_patterns as M
FEE = 0.00085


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
    risk = (e - stop) * side; best = e; end = min(len(c) - 1, i + M.MAX_HOLD)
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


def run(bars, kind, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        A = M.rma_atr(h, l, c); n = len(c); busy = -1
        for t, p in M.Det(o, h, l, c).run():
            if d.index[t] < M.D0 or t + 1 >= n or t + 1 <= busy:
                continue
            r = sim(o, h, l, c, A, t + 1, p["bull"], kind, p["stop"], p["target"])
            if r is None:
                continue
            e = o[t + 1]; side = 1 if p["bull"] else -1
            sp, tpp = abs(e - p["stop"]) / e, abs(p["target"] - e) / e
            ctl = []
            for s in rg.integers(600, n - 2, n_ctrl):
                es = o[s]
                x = sim(o, h, l, c, A, s, p["bull"], kind, es * (1 - side * sp), es * (1 + side * tpp))
                if x is not None:
                    ctl.append(x)
            busy = t + 1
            rows.append(dict(ts=d.index[t], r=r, ctrl=np.mean(ctl) if ctl else np.nan))
    return pd.DataFrame(rows).dropna().sort_values("ts")


def report(label, df, tmin=2.6):
    df = df.assign(x=df.r - df.ctrl)
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > tmin and h1 > 0 and h2 > 0 and df.r.mean() > 0
    print(f"  {label:<34}{len(df):6d} trades  win {(df.r>0).mean()*100:3.0f}%  avg {df.r.mean():+.3f}R  random {df.ctrl.mean():+.3f}R"
          f"  excess {df.x.mean():+.3f}R  t {t:+.2f}  halves {h1:+.3f} / {h2:+.3f}  {'PASS' if ok else 'REJECT'}")


def main():
    rg = np.random.default_rng(31)
    names = {"X1": "indicator stop + 2 ATR target", "X2": "1 ATR stop, 2 ATR target", "X3": "1.5 ATR stop, 3 ATR trail", "X4": "indicator stop + target"}
    for tf in ("4h", "12h", "1h"):
        bars = M.load(tf); print(f"\n== {tf}, {len(bars)} coins, 2023-26 ==", flush=True)
        for k, nm in names.items():
            report(f"{k} {nm}", run(bars, k, rg))


if __name__ == "__main__":
    main()
