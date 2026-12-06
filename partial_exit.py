#!/usr/bin/env python3
"""
partial_exit.py -- partial profit + break-even + faster Supertrend trail on the 12h flip (6 Dec 2026).

Entry (unchanged): 12h Supertrend(10,3) + structure flip; run with and without the volume>1.5x gate.
1R = distance from the entry close to the Supertrend(10,3) line at entry (the initial stop).
Exits, fixed before the run (all on closes -- the engine holds positions close to close):
  E2         engulfing / swing exit (current best, baseline)
  P{r}_{m}   take HALF off when the close reaches +r R (r = 1.0 or 1.5); then the stop for the rest
             moves to break-even; the rest trails a faster Supertrend(10, m) (m = 1.5 or 2.0) and exits
             on a close beyond it. Before the partial: exit on a close beyond the initial stop.
  T_{m}      no partial: trail everything with Supertrend(10, m) from entry (initial stop until the
             fast line is tighter)
Cells: 4 partial + 2 trail variants per entry = 12 -> bar t > 2.6 AND better than E2 in both halves.
Universe: 25 coins with volume data, 12h, 2023-26. Book, control, null as ms_lab.
USAGE  python3 -u partial_exit.py
"""
import math
import numpy as np, pandas as pd
import ms_lab as M, ms_exits as X, v29_test as V, flow_confirm as F, regime_filter as RF, setup_lab as S

_C = {}


def build(kind, gate_vol, o, h, l, c, v):
    if kind == "E2":
        p = X.build("E2", o, h, l, c, 10)
    else:
        tr, fu, fl = V.supertrend(h, l, c, 10, 3.0)
        sdir, _, _ = M.leviathan(h, l, c, 10)
        st = np.where(tr == 0, np.nan, tr.astype(float))
        agree = np.where(np.isfinite(st) & np.isfinite(sdir), np.where(st == sdir, st, 0.0), np.nan)
        m = float(kind.split("_")[1])
        _, fu2, fl2 = V.supertrend(h, l, c, 10, m)
        r_tgt = float(kind[1:].split("_")[0]) if kind.startswith("P") else None
        p = np.full(len(c), np.nan); cur = 0.0; size = 1.0; ent = stop0 = np.nan; trail = np.nan
        for t in range(1, len(c)):
            a = agree[t]
            if not np.isfinite(a):
                continue
            if cur != 0:
                side = cur
                fast = fl2[t] if side > 0 else fu2[t]
                if size == 1.0:
                    if r_tgt is not None and (c[t] - ent) * side >= r_tgt * abs(ent - stop0):
                        size = 0.5; trail = ent                      # half off, stop to break-even
                    elif r_tgt is None and np.isfinite(fast):
                        trail = max(stop0, fast) if side > 0 else min(stop0, fast)
                if size == 0.5 and np.isfinite(fast):
                    trail = max(trail, fast) if side > 0 else min(trail, fast)
                level = trail if np.isfinite(trail) else stop0
                if (c[t] < level) if side > 0 else (c[t] > level):
                    cur = 0.0
            fresh = np.isfinite(agree[t - 1]) and a != 0 and a != agree[t - 1]
            if cur == 0 and fresh:
                line = fl[t] if a > 0 else fu[t]
                if np.isfinite(line) and (c[t] - line) * a > 0:
                    cur, size, ent, stop0, trail = a, 1.0, c[t], line, np.nan
            p[t] = cur * size
    if gate_vol:
        with np.errstate(invalid="ignore"):
            vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
            ok = (v > 1.5 * vavg).astype(float)
        sign = np.sign(np.nan_to_num(p)); sign = np.where(np.isfinite(p), sign, np.nan)
        g = RF.gate(sign, ok)
        p = np.where(np.isfinite(p), np.where(g == 0, 0.0, p), np.nan)
    return p


def ev(bars, kind, gate_vol, rg):
    M.build = lambda k, h, l, c, n: build(kind, gate_vol, _C["o"], h, l, c, _C["v"])
    ss, cc, tr = [], [], 0
    for coin, d in bars.items():
        _C["o"], _C["v"] = d.open.to_numpy(float), d.volume.to_numpy(float)
        s, c, t = M.evaluate({coin: d}, "x", 10, rg); ss.append(s.rename(coin)); cc.append(c.rename(coin)); tr += t
    return pd.concat(ss, axis=1).mean(axis=1), pd.concat(cc, axis=1).mean(axis=1), tr


def main():
    rg = np.random.default_rng(15)
    sr = lambda y: y.mean() / y.std() * math.sqrt(365)
    bars = F.load12()
    kinds = ["P1.0_1.5", "P1.0_2.0", "P1.5_1.5", "P1.5_2.0", "T_1.5", "T_2.0"]
    for gate_vol in (True, False):
        print(f"\n== 12h flip {'+ volume>1.5x' if gate_vol else '(no volume gate)'}, {len(bars)} coins ==")
        s0, c0, t0 = ev(bars, "E2", gate_vol, rg)
        M.report("E2 engulfing/swing (baseline)", s0, c0, t0, tmin=99)
        mid = s0.index[len(s0) // 2]
        for k in kinds:
            s1, c1, t1 = ev(bars, k, gate_vol, rg)
            lab = (f"half at {k[1:4]}R, BE, trail ST(10,{k.split('_')[1]})" if k.startswith("P")
                   else f"trail all ST(10,{k.split('_')[1]})")
            M.report(lab, s1, c1, t1, tmin=2.6)
            b1 = sr(s1[s1.index < mid]) - sr(s0[s0.index < mid]); b2 = sr(s1[s1.index >= mid]) - sr(s0[s0.index >= mid])
            print(f"      vs E2: halves {b1:+.2f} / {b2:+.2f}")
    print("\n== null: random-walk prices, real volume ==")
    for seed in (1, 2):
        fake = S.fake_world(bars, seed)
        for coin in fake: fake[coin]["volume"] = bars[coin]["volume"].to_numpy()
        for k in ("E2", "P1.0_2.0"):
            M.report(f"fake{seed} {k}", *ev(fake, k, True, rg), tmin=99)


if __name__ == "__main__":
    main()
