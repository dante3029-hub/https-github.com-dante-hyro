#!/usr/bin/env python3
"""hist_rebal.py -- rebalancing premium on Binance 2020-23 WITH dead coins (LUNA, FTT, ...). Fixed before running.
  universe  point in time: the 10 coins with the highest quote volume over the previous 30 days,
            among coins trading that day (nothing chosen with hindsight)
  A FIXED   basket picked once at the start, kept to the end; a coin that stops trading is sold
            at its last close and the money goes to the survivors
  B ROLLING basket re-picked every 91 days (dropouts sold, newcomers bought at equal weight)
  each      buy & hold between picks  vs  rebalance to equal weight every 7 / 30 days
  costs     0.085% per side on every dollar traded
  verdict   premium (rebalanced minus hold) > 0 in both halves (split 2021-07-01), for weekly AND
            monthly, in A AND B. Anything less: rebalancing stays out of the book.
  python3 hist_rebal.py              server, cached Binance download (needs hist_test.py beside it)
  python3 hist_rebal.py --selftest   synthetic checks, runs anywhere"""
import sys, math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=RuntimeWarning)
FEE, TOPN, LOOKQ, REPICK = 0.00085, 10, 30, 91
def pick(PX, QV, t):
    alive = np.isfinite(PX[t]) & np.isfinite(PX[t - 1])
    q = np.nanmean(QV[max(0, t - LOOKQ):t], axis=0) if t > 0 else np.zeros(PX.shape[1])
    q = np.where(alive & np.isfinite(q), q, -1.0)
    top = np.argsort(q)[::-1][:TOPN]
    return [j for j in top if q[j] > 0]
def basket(PX, QV, start, k, rolling):
    """daily returns from start+1; k = rebalance every k days (0 = hold); rolling = re-pick every 91 days"""
    T, C = PX.shape; h = np.zeros(C); out = np.zeros(T); fees = 0.0
    def set_equal(names, total):
        nonlocal h, fees
        tgt = np.zeros(C)
        if names: tgt[names] = total / len(names)
        cost = np.abs(tgt - h).sum() * FEE; fees += cost
        h = tgt * (total - cost) / total if total > 0 else tgt
    set_equal(pick(PX, QV, start), 1.0)
    for t in range(start + 1, T):
        prev = h.sum()
        dead = (h > 0) & ~np.isfinite(PX[t])                       # stopped trading: sold at the last close
        if dead.any():
            live = (h > 0) & ~dead
            if live.any():                                          # sold at last close, pro rata into survivors;
                cash = h[dead].sum(); h[dead] = 0.0                 # a rebalancer re-equalises on its next date
                h[live] += cash * h[live] / h[live].sum()
            # (if every coin in the basket died at once, its value stays frozen at the last closes)
        r = np.where(np.isfinite(PX[t]) & np.isfinite(PX[t - 1]), PX[t] / np.where(np.isfinite(PX[t - 1]), PX[t - 1], 1) - 1, 0.0)
        r[np.abs(r) > 3] = 0.0                                     # data glitches (as hist_test.panels)
        h = h * (1 + r)
        tot = h.sum()
        if rolling and (t - start) % REPICK == 0:
            set_equal(pick(PX, QV, t), tot)
        elif k and (t - start) % k == 0:
            set_equal(list(np.flatnonzero(h > 0)), tot)
        out[t] = h.sum() / prev - 1 if prev > 0 else 0.0
    return out
def report(dates, PX, QV, split, start):
    print(f"\n  Rebalancing premium, {dates[start].date()} -> {dates[-1].date()}, split {split.date()}\n")
    ok_all = True
    first = [j for j in pick(PX, QV, start)]
    print(f"  starting basket (point in time): {', '.join(COINS[j] for j in first)}")
    for rolling, lab in ((False, "A fixed basket"), (True, "B re-picked every 91 days")):
        bh = basket(PX, QV, start, 0, rolling); x0 = bh[start + 1:]; d = dates[start + 1:]; m1 = d < split
        print(f"\n  {lab}")
        for k, name in ((0, "buy and hold"), (7, "rebalance weekly"), (30, "rebalance monthly")):
            x = basket(PX, QV, start, k, rolling)[start + 1:] if k else x0
            eq = np.cumprod(1 + x); cg = eq[-1] ** (365 / len(x)) - 1; dd = (eq / np.maximum.accumulate(eq) - 1).min()
            s = x.mean() / x.std() * math.sqrt(365)
            line = f"    {name:<18} {cg*100:+7.1f}%/yr  Sharpe {s:5.2f}  worst DD {dd*100:6.1f}%"
            if k:
                p = x - x0; h1, h2 = p[m1].mean() * 365 * 100, p[~m1].mean() * 365 * 100; ok = h1 > 0 and h2 > 0; ok_all &= ok
                line += f"  premium {p.mean()*365*100:+5.1f}%/yr (halves {h1:+.1f}% / {h2:+.1f}%)  {'pass' if ok else 'FAIL'}"
            print(line)
        yr = pd.Series(x0, index=d).groupby(d.year).apply(lambda s: np.prod(1 + s) - 1)
        wk = pd.Series(basket(PX, QV, start, 7, rolling)[start + 1:], index=d).groupby(d.year).apply(lambda s: np.prod(1 + s) - 1)
        print("    by year (hold / weekly): " + "  ".join(f"{y}: {a*100:+.0f}% / {b*100:+.0f}%" for y, a, b in zip(yr.index, yr, wk)))
    print(f"\n  VERDICT: {'PASS -- rebalancing premium survives dead coins' if ok_all else 'REJECT -- rebalancing stays out of the book'}")
COINS = []
def selftest():
    global COINS
    rg = np.random.default_rng(1); T, C = 400, 12; COINS = [f"C{j}" for j in range(C)]
    PX = np.cumprod(1 + rg.normal(0, 0.03, (T, C)), axis=0) * 10; QV = np.ones((T, C)) * np.arange(C, 0, -1)
    flat = np.ones((T, C)); ok = True
    a = basket(flat, QV, 31, 0, False); b = basket(flat, QV, 31, 7, False)
    ok &= abs(a[32:]).max() < 1e-12 and abs(b[33:]).max() < 1e-12                       # flat prices: no P&L, no churn
    print(f"  flat prices -> zero return, no repeat fees: {'ok' if ok else 'FAIL'}")
    PX2 = PX.copy(); PX2[200:, 0] = PX2[199, 0] * np.linspace(1, 0.001, T - 200); PX2[300:, 0] = np.nan   # coin 0 collapses, delists
    h = basket(PX2, QV, 31, 0, False); w = basket(PX2, QV, 31, 7, False)
    loss_h, loss_w = np.prod(1 + h[200:300]), np.prod(1 + w[200:300])
    ok2 = loss_w < loss_h and np.isfinite(h).all() and np.isfinite(w).all()
    print(f"  collapsing coin hurts the rebalanced basket more (it keeps buying it): {'ok' if ok2 else 'FAIL'}"
          f"  (hold x{loss_h:.3f}, weekly x{loss_w:.3f} over the collapse)")
    PX3 = np.ones((T, C)); PX3[100:, 1] = 2.0                                           # one coin doubles once
    h3 = basket(PX3, QV, 31, 0, False); ok3 = abs(np.prod(1 + h3) - (1 + 1 / 10)) < 1e-9
    print(f"  hand case: 1 of 10 coins doubles -> hold basket +10%: {'ok' if ok3 else 'FAIL'}")
    PX4 = np.ones((T, C)); PX4[150:, 2] = np.nan; h4 = basket(PX4, QV, 31, 0, False)
    ok4 = abs(h4[150]) < 1e-12 and np.isfinite(h4).all()
    print(f"  delisted coin sold flat at last close, no jump that day: {'ok' if ok4 else 'FAIL'}")
    print("  SELFTEST " + ("PASSED" if ok and ok2 and ok3 and ok4 else "FAILED"))
if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit(0)
    import hist_test as HT
    px, fn = HT.download(); P = HT.panels(px, fn); COINS = P["coins"]
    report(P["dates"], P["PX"], P["QV"], HT.SPLIT, HT.WARMUP)
