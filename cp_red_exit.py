#!/usr/bin/env python3
"""cp_red_exit.py -- Dante's idea (1 Dec 2026), fixed before running:
  entry  Break Res label (corrected port) -> long next open
  exit   next open after the first RED diamond (resistance holds / support-as-resistance holds)
         or a Break Sup label, whichever comes first; no time limit; 0.17% round trip
  verdict avg > random, monthly t > 2, both halves > 0 -- on 2023-26 AND on Binance 2020-23
  python3 cp_red_exit.py         (2023-26 here)     python3 cp_red_exit.py --hist   (server)"""
import sys, numpy as np, pandas as pd
import cp_labels as CL, breaks_chand as BC
RT = 0.0017
def trades(o, h, l, c, v):
    marks = []; lab = CL.labels(o, h, l, c, v, marks=marks)
    stops = sorted([e for e, k in marks if k == "red"] + [e for e, s, k in lab if s < 0])
    out, busy = [], -1
    for eb, s, k in lab:
        if s < 0 or eb <= busy or not np.isfinite(o[eb]): continue
        nx = [e for e in stops if e > eb]
        ex = nx[0] if nx else len(c) - 1
        px = o[ex] if nx else c[ex]
        if np.isfinite(px): out.append((eb, ex, 1, px / o[eb] - 1 - RT)); busy = ex
    return out
def main():
    rows, pool = [], {}
    if "--hist" in sys.argv:
        import hist_test as HT
        px, fn = HT.download(); P = HT.panels(px, fn); dates = P["dates"]
        for j, coin in enumerate(P["coins"]):
            o, h, l, c, v = P["O"][:, j], P["H"][:, j], P["L"][:, j], P["PX"][:, j], P["QV"][:, j]
            for eb, ex, s, r in trades(o, h, l, c, v): rows.append((dates[eb], coin, s, eb, ex, r))
            pool[coin] = (o, c)
        BC.evaluate(rows, pool, HT.SPLIT, f"Break Res long, exit on red diamond / Break Sup, Binance {dates[0].date()} -> {dates[-1].date()}")
    else:
        import event_audit as EA, short_risk as SR, fvg_revisit as FV
        for coin in FV.top_by_liquidity(SR.universe(), EA.load_bars, 30):
            d = EA.load_bars(coin, 1).resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
            o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
            for eb, ex, s, r in trades(o, h, l, c, v): rows.append((d.index[eb], coin, s, eb, ex, r))
            pool[coin] = (o, c)
        BC.evaluate(rows, pool, None, "Break Res long, exit on red diamond / Break Sup, top 30, 2023-26")
if __name__ == "__main__":
    main()
