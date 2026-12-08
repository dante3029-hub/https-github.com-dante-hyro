#!/usr/bin/env python3
"""pattern_2atr.py -- MarkitTick patterns, enter on confirmation (next open after detection), NO stop,
take profit at +2 x ATR(14) (intrabar limit), else exit at the close after 200 bars (8 Dec 2026).
Returns in % of entry after 0.085%/side fees, and in ATR units. Control: 20 random entries per trade, same coin,
same side, same exit rule. Bar: excess t > 2.3 (3 timeframes), both halves > 0, average > 0. Also shows the
worst trades and how long losers are held, because with no stop the losses have no floor.
USAGE python3 -u pattern_2atr.py"""
import math, numpy as np, pandas as pd
import markittick_patterns as M, setup_lab as S
FEE = 0.00085


def sim(o, h, l, c, A, i, bull):
    side = 1 if bull else -1; e = o[i]; a = A[i - 1]
    if not (np.isfinite(e) and np.isfinite(a) and a > 0):
        return None
    tp = e + side * 2 * a; end = min(len(c) - 1, i + M.MAX_HOLD)
    for j in range(i, end + 1):
        if (h[j] >= tp) if bull else (l[j] <= tp):
            return side * (tp / e - 1) - 2 * FEE, 2 * a / e, j - i, "tp"
    return side * (c[end] / e - 1) - 2 * FEE, 2 * a / e, end - i, "time"


def run(bars, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        A = M.rma_atr(h, l, c); n = len(c); busy = -1
        for t, p in M.Det(o, h, l, c).run():
            if d.index[t] < M.D0 or t + 1 >= n or t + 1 <= busy:
                continue
            r = sim(o, h, l, c, A, t + 1, p["bull"])
            if r is None:
                continue
            ret, tp_pct, bars_held, why = r
            ctl = [x[0] for x in (sim(o, h, l, c, A, s, p["bull"]) for s in rg.integers(600, n - 2, n_ctrl)) if x]
            busy = t + 1 + bars_held
            rows.append(dict(ts=d.index[t], coin=coin, bull=p["bull"], r=ret, atr_units=ret / (tp_pct / 2), ctrl=np.mean(ctl), held=bars_held, why=why))
    return pd.DataFrame(rows).sort_values("ts")


def report(label, df, tmin=2.3):
    df = df.assign(x=df.r - df.ctrl)
    m = df.groupby(df.ts.dt.to_period("M")).x.mean(); t = m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))
    mid = df.ts.iloc[len(df) // 2]; h1, h2 = df.x[df.ts < mid].mean(), df.x[df.ts >= mid].mean()
    ok = t > tmin and h1 > 0 and h2 > 0 and df.r.mean() > 0
    tp = df.why == "tp"
    print(f"  {label:<6}{len(df):6d} trades  hit +2ATR {tp.mean()*100:3.0f}%  avg {df.r.mean()*100:+.2f}%/trade ({df.atr_units.mean():+.2f} ATR)"
          f"  random {df.ctrl.mean()*100:+.2f}%  excess {df.x.mean()*100:+.2f}%  t {t:+.2f}  halves {h1*100:+.2f} / {h2*100:+.2f}"
          f"  | losers held {df.held[~tp].median():.0f} bars, avg loser {df.r[~tp].mean()*100:+.1f}%, worst {df.r.min()*100:+.0f}%  {'PASS' if ok else 'REJECT'}")


def main():
    rg = np.random.default_rng(22)
    for tf in ("4h", "12h", "1h"):
        bars = M.load(tf); print(f"\n== {tf}, {len(bars)} coins, 2023-26 ==", flush=True)
        report(tf, run(bars, rg))
        if tf == "4h":
            for seed in (1, 2):
                report(f"fake{seed}", run(S.fake_world(bars, seed), rg), tmin=99)


if __name__ == "__main__":
    main()
