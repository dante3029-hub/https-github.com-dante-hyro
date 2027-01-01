#!/usr/bin/env python3
"""limit_fill.py -- PRE-REGISTERED 1 Jan 2027: do limit orders really save money on the live Supertrend system (4h + 8h, new exit, 25 coins)?
MARKET (now)   0.085%/side: 0.055% fee + 0.03% slippage.   LIMIT filled: 0.02% fee, no slippage.
PLAN   At the signal put a limit 0.01% better than the open. Filled only if, within WAIT hours, price trades THRU beyond it (1h highs/
       lows), because touching is no guarantee in a queue. Not filled -> market at the price when WAIT ends, full 0.085%.
       Same for exits on the Supertrend flip. STOP exits always stay market orders. Bet size unchanged (original stop distance).
PRIMARY  entry + flip exit, WAIT 1h, THRU 0.05%. PASS: gain in R per trade t > 2.5 (months), > 0 in both halves (split 2025-01-05), and > 0
         on 4h and 8h separately. Everything else is info, including SKIP (never chase: unfilled = no trade)."""
import numpy as np, pandas as pd, dante_st_system as D, dante_exit_test as XT
D.simulate = XT.VARIANTS["B no TP1, ST flip only"]; TAKER, MAKER, BETTER, SPLIT = .00085, .0002, .0001, pd.Timestamp("2025-01-05")
def fill(k, t, buy, wait, thru):
    """-> (filled, price, fee) ; buy = +1 / -1"""
    a = k.index.searchsorted(t); w = k.iloc[a:a + wait]
    if len(w) < wait or w.index[0] != t: return None
    lim = w.open.iloc[0] * (1 - buy * BETTER); ok = (w.low.min() <= lim * (1 - thru)) if buy > 0 else (w.high.max() >= lim * (1 + thru))
    return (True, lim, MAKER) if ok else (False, w.close.iloc[-1], TAKER)
def trades():
    o = []
    for tf, h in (("4h", 4), ("8h", 8)):
        bars, raw = D.load(tf); df = D.run(bars, raw, tf, np.random.default_rng(1), 2)
        for a in df.itertuples():
            b = bars[a.coin]; i = b.index.get_loc(a.ts); x = i + a.bars; e = b.open.iloc[i + 1]; risk = a.pct * e
            px = e + a.side * (a.r + 2 * D.SIDE_FEE * e / risk) * risk; flip = abs(px / b.open.iloc[x] - 1) < 1e-9 and x > i + 1 and D_dir(b, x - 1) == -a.side
            o.append((a.ts, tf, a.coin, a.side, a.r, e, risk, b.index[i + 1], b.index[x] if flip else pd.NaT, b.open.iloc[x]))
    return pd.DataFrame(o, columns="ts tf coin side r e risk t_in t_out xo".split()), raw
_c = {}
def D_dir(b, j):
    if id(b) not in _c: _c[id(b)] = D.V.supertrend(*(b[c].to_numpy(float) for c in ("high", "low", "close")), 10, 3.0)[0]
    return _c[id(b)][j]
def gains(T, raw, wait, thru, chase=True):
    out = np.zeros((len(T), 4))
    for n, a in enumerate(T.itertuples()):
        k = raw[a.coin]; f = fill(k, a.t_in, a.side, wait, thru); g = 0.
        if f:
            out[n, 1] = f[0]; g = (a.side * (a.e - f[1]) + (TAKER - f[2]) * a.e) / a.risk
            if not chase and not f[0]: out[n] = (-a.r, 0, np.nan, 0); continue
        out[n, 3] = g; out[n, 2] = np.nan
        if pd.notna(a.t_out) and (q := fill(k, a.t_out, -a.side, wait, thru)): out[n, 2] = q[0]; g += (a.side * (q[1] - a.xo) + (TAKER - q[2]) * a.e) / a.risk
        out[n, 0] = g
    return out
def t_m(x, ts): m = pd.Series(np.asarray(x)).groupby(ts.dt.to_period("M").astype(str).to_numpy()).mean(); return m.mean() / (m.std() / len(m) ** .5)
if __name__ == "__main__":
    assert fill(pd.DataFrame(dict(open=[100.], high=[101.], low=[99.9], close=[101.]), [pd.Timestamp("2024")]), pd.Timestamp("2024"), 1, 1, .0005)[0]
    assert fill(pd.DataFrame(dict(open=[100.], high=[101.], low=[99.95], close=[101.]), [pd.Timestamp("2024")]), pd.Timestamp("2024"), 1, 1, .0005) == (False, 101., TAKER)
    T, raw = trades(); print(f"{len(T)} trades, {T.r.mean():+.3f}R now; {T.t_out.notna().mean()*100:.0f}% exit on the flip, the rest at the stop"); h = T.ts < SPLIT
    def line(nm, wait, thru, chase=True):
        g = gains(T, raw, wait, thru, chase); x = g[:, 0]; tf = [x[(T.tf == q).to_numpy()].mean() for q in ("4h", "8h")]; r = (x[h].mean(), x[~h].mean()); t = t_m(x, T.ts); f = g[:, 1] == 1
        print(f"  {nm:<34} entries filled {f.mean()*100:3.0f}%, flip exits {np.nanmean(g[:,2])*100 if chase else float('nan'):3.0f}%  gain {x.mean():+.4f}R (halves {r[0]:+.4f} / {r[1]:+.4f}; 4h {tf[0]:+.4f}, 8h {tf[1]:+.4f}) t {t:+.2f}", flush=True); return g, x, r, tf, t
    g, x, r, tf, t = line("PRIMARY wait 1h, thru 0.05%", 1, .0005); f = g[:, 1] == 1
    print("  VERDICT:", "PASS" if t > 2.5 and min(*r, *tf) > 0 else "REJECT"); print(f"  (info) filled trades average {T.r[f].mean():+.3f}R, unfilled {T.r[~f].mean():+.3f}R; entry part of the gain {g[:,3].mean():+.4f}R")
    for w in (1, 2, 4): 
        for th in (.0002, .0005, .001): 
            if (w, th) != (1, .0005): line(f"(info) wait {w}h, thru {th*100:.2f}%", w, th)
    line("(info) SKIP if unfilled, 1h", 1, .0005, False); line("(info) SKIP if unfilled, 4h", 4, .0005, False)
