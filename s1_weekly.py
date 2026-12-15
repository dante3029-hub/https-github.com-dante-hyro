#!/usr/bin/env python3
"""
s1_weekly.py -- S1 residual momentum as a MANUAL, once-a-week strategy (pre-registered 15 Dec 2026, committed
before the first run). Needs s1_hist.py in the same folder (data loaders and helpers).

WHY  S1 passed the side-strategy battery but trades ~5-15 small orders a day (7 daily slices + a market hedge):
     not tradeable by hand. This is the hand-tradeable version. Same signal, simpler execution.

RULES (fixed)
  signal   exactly S1's: residual return = coin return - beta x equal-weight market return (60-day beta, min 40);
           score = 21-day sum of residual returns (min 15 days).
  when     once a week, at the Monday 00:00 UTC daily close (11am Melbourne in summer). Orders at that price.
  picks    LONG the 3 highest scores, SHORT the 3 lowest (needs >= 12 coins with a score).
  sizing   each long 1/6 of the account (0.5 gross long). Shorts start at 1/6 each and are scaled together so the
           short side's beta equals the long side's (net beta ~0, no hedge basket needed); scale kept in [0.5, 2].
           Positions are then left alone for the week (sizes drift with price, as a hand trader's would).
  stop     variant A: no stop.   variant B: close a position if price moves 30% against it from that Monday's
           price (checked on daily highs/lows, filled at the stop price), flat until the next Monday.
  costs    0.085% per side on every change at the weekly rebalance and on stop fills; funding charged where funding
           data exists (local run only).
CONTROL  50 draws of the same thing with random coins (3 long / 3 short, same sizing and stop). Excess = S1W - control.
PRE-REGISTERED VERDICTS
  local (2023-26)   PASS if variant A or B has monthly t > 2.3 and Sharpe > 0 in both halves (split 2025-01-05).
                    B is the one to trade if both pass (it caps squeezes).
  hist  (2019-23)   PASS if the chosen variant has net monthly t > 2.0 AND excess t > 2.0, Sharpe > 0 in both halves.
INFO (not part of the verdicts)  2 and 4 per side; coins changed per week (workload); worst week; worst single
  position-week; weeks up; by year; correlation with the full daily S1.
USAGE  python3 s1_weekly.py --local | --hist | --selftest
"""
import math
import sys
import warnings

import numpy as np
import pandas as pd

import s1_hist as H

warnings.filterwarnings("ignore")
FEE = 0.00085
SPLIT_LOCAL = pd.Timestamp("2025-01-05")


def run_weekly(C, Hh, Ll, R, beta, score, F, k=3, stop=None, rg=None):
    """returns daily equity returns (Series), per-week coin changes, per-position-week returns."""
    idx, n = C.index, C.shape[1]
    Cv, Hv, Lv = C.to_numpy(), Hh.to_numpy(), Ll.to_numpy()
    Rv = np.nan_to_num(R.to_numpy()); Bv = beta.to_numpy(); Sv = score.to_numpy()
    Fv = np.nan_to_num(F.reindex(index=idx, columns=C.columns).to_numpy()) if F is not None else np.zeros_like(Rv)
    notional = np.zeros(n); entry = np.full(n, np.nan); start_val = np.zeros(n)
    eq = 1.0; rets = np.zeros(len(idx)); changes, posweek = [], []
    started = False; prev_side = np.zeros(n)
    for t in range(len(idx)):
        pnl = 0.0
        if t > 0 and notional.any():
            for i in np.flatnonzero(notional):
                side = 1.0 if notional[i] > 0 else -1.0
                pnl -= notional[i] * Fv[t, i]                         # funding (long pays when positive)
                hit = False
                if stop is not None and np.isfinite(entry[i]):
                    lvl = entry[i] * (1 - side * stop)
                    if (side > 0 and np.isfinite(Lv[t, i]) and Lv[t, i] <= lvl) or \
                       (side < 0 and np.isfinite(Hv[t, i]) and Hv[t, i] >= lvl):
                        if np.isfinite(Cv[t - 1, i]) and Cv[t - 1, i] > 0:
                            rs = lvl / Cv[t - 1, i] - 1
                            pnl += notional[i] * rs - abs(notional[i] * (1 + rs)) * FEE
                            posweek.append(side * (lvl / entry[i] - 1))
                            notional[i] = 0.0; entry[i] = np.nan; hit = True
                if not hit:
                    pnl += notional[i] * Rv[t, i]
                    notional[i] *= (1 + Rv[t, i])
        rets[t] = pnl / eq if eq > 0 else 0.0
        eq += pnl
        if idx[t].dayofweek != 6:                                   # rebalance at the Sunday daily close only
            continue
        # close out the week: record each held position's week
        for i in np.flatnonzero(notional):
            if np.isfinite(entry[i]) and np.isfinite(Cv[t, i]):
                posweek.append((1.0 if notional[i] > 0 else -1.0) * (Cv[t, i] / entry[i] - 1))
        ok = np.isfinite(Sv[t]) & np.isfinite(Bv[t]) & np.isfinite(Cv[t])
        target = np.zeros(n)
        if ok.sum() >= 12:
            cand = np.flatnonzero(ok)
            if rg is None:
                order = cand[np.argsort(-Sv[t, cand], kind="stable")]
                longs, shorts = order[:k], order[-k:]
            else:
                pick = rg.choice(cand, 2 * k, replace=False); longs, shorts = pick[:k], pick[k:]
            b = np.clip(Bv[t], 0.2, None)
            target[longs] = 0.5 / k
            kf = np.clip((b[longs] * 0.5 / k).sum() / (b[shorts] * 0.5 / k).sum(), 0.5, 2.0)
            target[shorts] = -(0.5 / k) * kf
            started = True
        tgt_val = target * eq
        fee = np.abs(tgt_val - notional).sum() * FEE
        eq -= fee; rets[t] -= fee / (eq + fee) if (eq + fee) > 0 else 0.0
        side_now = np.sign(target)
        if started:
            changes.append(int((side_now != prev_side).sum()))
        prev_side = side_now
        notional = tgt_val.copy()
        entry = np.where(target != 0, Cv[t], np.nan)
    s = pd.Series(rets, index=idx)
    first = next((d for d in idx if d.dayofweek == 6 and s.index.get_loc(d) > 70), idx[0])
    return s[s.index > first], changes, np.array(posweek)


def main():
    mode = "selftest" if "--selftest" in sys.argv else "local" if "--local" in sys.argv else "hist"
    data = H.selftest_data() if mode == "selftest" else H.load_local() if mode == "local" else H.load_hist()
    C, Hh, Ll = H.frames(data)
    R = C.pct_change(fill_method=None).clip(-0.9, 3.0)
    M = R.mean(axis=1).where(R.notna().sum(axis=1) >= 10)
    beta, Mb = H.roll_beta(R, M)
    score = (R - beta.shift(1) * Mb).rolling(21, min_periods=15).sum()
    F = H.load_funding(C.index, list(C.columns)) if mode == "local" else None
    print(f"\n== S1 WEEKLY (manual), {mode}: {C.shape[1]} coins, {C.index[0].date()} -> {C.index[-1].date()} ==")
    res = {}
    for name, stop in (("A no stop", None), ("B 30% stop", 0.30)):
        p, ch, pw = run_weekly(C, Hh, Ll, R, beta, score, F, k=3, stop=stop)
        rg = np.random.default_rng(15)
        ctl = pd.concat([run_weekly(C, Hh, Ll, R, beta, score, F, k=3, stop=stop, rg=rg)[0] for _ in range(50)], axis=1).mean(axis=1)
        ex = p - ctl.reindex(p.index)
        split = SPLIT_LOCAL if mode == "local" else p.index[len(p) // 2]
        h1, h2 = H.sh(p[p.index < split]), H.sh(p[p.index >= split])
        eqc = (1 + p).cumprod(); dd = (eqc / eqc.cummax() - 1).min()
        wk = p.resample("W-SUN").sum()
        res[name] = dict(t=H.tmon(p), h1=h1, h2=h2, tex=H.tmon(ex))
        print(f"  {name:<11} Sharpe {H.sh(p):5.2f}  halves {h1:5.2f} / {h2:5.2f}  t {H.tmon(p):+5.2f}  "
              f"{p.mean()*36500:+6.1f}%/yr  worst DD {dd*100:6.1f}%  | vs random: t {H.tmon(ex):+5.2f}")
        print(f"              weeks up {int((wk > 0).sum())}/{len(wk)}, worst week {wk.min()*100:+.1f}%, "
              f"coins changed per week {np.mean(ch):.1f} (of 6), worst position-week {pw.min()*100:+.0f}%")
        print("              by year: " + "  ".join(f"{y} {H.sh(g):+.2f} ({g.sum()*100:+.1f}%)" for y, g in p.groupby(p.index.year)))
    # INFO: other sizes
    print("  INFO (not part of the verdict):")
    for k in (2, 4):
        p, ch, _ = run_weekly(C, Hh, Ll, R, beta, score, F, k=k, stop=0.30)
        split = SPLIT_LOCAL if mode == "local" else p.index[len(p) // 2]
        print(f"    {k} per side, 30% stop: Sharpe {H.sh(p):.2f}  halves {H.sh(p[p.index<split]):.2f} / {H.sh(p[p.index>=split]):.2f}  "
              f"t {H.tmon(p):+.2f}  changes/week {np.mean(ch):.1f}")
    if mode == "local":
        ok = {k: v["t"] > 2.3 and v["h1"] > 0 and v["h2"] > 0 for k, v in res.items()}
        chosen = "B 30% stop" if ok["B 30% stop"] else ("A no stop" if ok["A no stop"] else None)
        print(f"\n  PRE-REGISTERED VERDICT (2023-26): {'PASS -> trade ' + chosen if chosen else 'REJECT'}")
    else:
        for k, v in res.items():
            ok = v["t"] > 2.0 and v["tex"] > 2.0 and v["h1"] > 0 and v["h2"] > 0
            print(f"  PRE-REGISTERED VERDICT ({mode}) {k}: {'PASS' if ok else 'REJECT'}")
    print()


if __name__ == "__main__":
    main()
