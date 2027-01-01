#!/usr/bin/env python3
"""prove_it_hist.py -- PRE-REGISTERED 1 Jan 2027, before any 2019-23 result. The FILTER from prove_it.py, FROZEN after learning on 2023-26 only
(prove_it_model.json), on Binance 2019-23 which it has never seen (59 coins, dead ones included), 4h + 8h, tight 0.25x stop, same costs.
CLUE SO FAR (2023-26, each pick made before its result): kept +0.57R, dropped -0.20R; shuffled data matches that 2.6% of the time.
PASS  (1) kept minus dropped: monthly t > 2.0 and > 0 in both halves (split Jul 2021), AND (2) TIGHT+FILTER, scaled to the live system's worst
      drawdown, earns more than the live system in both halves. One try. No retuning afterwards.
USAGE python3 prove_it_hist.py   (needs prove_it.py, prove_it_model.json, dante_st_hist.py beside it; prices cached in ~/binance_hist)"""
import json, os, sys, types
import numpy as np, pandas as pd
import dante_st_hist as D
sys.modules["dante_st_system"] = D                                   # prove_it's rules, run on the 2019-23 loader
try: import sklearn.ensemble                                          # only needed to learn; here the model is frozen
except ImportError: m = types.ModuleType("sklearn.ensemble"); m.HistGradientBoostingRegressor = None; sys.modules["sklearn"] = types.ModuleType("sklearn"); sys.modules["sklearn.ensemble"] = m
import prove_it as P
def score(F, M):
    z = np.clip((F - np.array(M["mu"])) / np.array(M["sd"]), -3, 3) @ np.array(M["b"]); g = np.full(len(F), M["base"])
    for t in M["trees"]:
        for i, x in enumerate(F):
            k = 0
            while not t[k][0]: k = t[k][3] if x[t[k][1]] <= t[k][2] else t[k][4]
            g[i] += t[k][5]
    return (z - M["zm"]) / M["zs"] + (g - M["gm"]) / M["gs"]
def main(load=None):
    M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prove_it_model.json"))); P.SPLIT = D.SPLIT; P.DATA = {}
    for tf in ("4h", "8h"):
        D.TF = tf; b = (load or D.load)(); P.DATA[tf] = (b, b)
    V, T = P.build("LIVE"), P.build("TIGHT"); k = score(P.features(T), M) > M["cut"]; r = T.r.to_numpy(); h = (T.inn < D.SPLIT).to_numpy(); f = lambda q: r[q].mean()
    g = pd.DataFrame(dict(m=T.inn.dt.strftime("%Y-%m"), k=k, r=r)); d = (g[g.k].groupby("m").r.mean() - g[~g.k].groupby("m").r.mean()).dropna(); t = d.mean() / (d.std() / len(d) ** .5); a, b = f(k & h) - f(~k & h), f(k & ~h) - f(~k & ~h)
    print(f"\n== FROZEN FILTER on 2019-23, never seen: {len(T)} trades ==\n  kept {k.sum()} trades {f(k):+.3f}R, dropped {(~k).sum()} trades {f(~k):+.3f}R | halves: kept {f(k&h):+.3f} / {f(k&~h):+.3f}, dropped {f(~k&h):+.3f} / {f(~k&~h):+.3f} | t {t:+.2f}\n")
    P.report("LIVE", V, V, False); P.report("TIGHT", T, V, False); P.report("TIGHT+FILTER", T[k], V, False)
    def tot(Q, s=1.): e, dd = P.curve(Q); q = (e.index < D.SPLIT); return e[q].sum() * s, e[~q].sum() * s, dd
    l = tot(V); u = tot(T[k], l[2] / tot(T[k])[2]); ok = t > 2 and a > 0 and b > 0 and u[0] > l[0] and u[1] > l[1]; print("\n  PRE-REGISTERED VERDICT:", "PASS" if ok else "REJECT"); return ok
if __name__ == "__main__": main()
