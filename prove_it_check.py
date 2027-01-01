"""prove_it_check.py -- exploratory, AFTER seeing prove_it.py (1 Jan 2027). Is the FILTER split luck? Which inputs drive it? Does it help the LIVE stop?"""
import numpy as np, pandas as pd, prove_it as P, dante_st_system as D
P.DATA = {tf: D.load(tf) for tf in ("4h", "8h")}; T, V = P.build("TIGHT"), P.build("LIVE"); F = P.features(T); N = ["day", "day", "hour", "hour", "volume", "stop size", "coin 7d", "market 3d", "daily trend age", "whipsaw", "distance from avg", "8h"]
key = ["ts", "coin", "tf"]; lr = T[key].merge(V[key + ["r"]].drop_duplicates(key), on=key, how="left").r.to_numpy()
def split(k, u, r, s=""):
    g = pd.DataFrame(dict(m=T.inn.dt.strftime("%Y-%m"), k=k, r=r))[u]; d = (g[g.k].groupby("m").r.mean() - g[~g.k].groupby("m").r.mean()).dropna(); h = (T.inn < T.inn[u].median()).to_numpy(); f = lambda q: np.nanmean(r[q])
    print(f"  {s:<30} kept {f(u&k):+.3f} dropped {f(u&~k):+.3f} | halves: kept {f(u&k&h):+.3f}/{f(u&k&~h):+.3f} dropped {f(u&~k&h):+.3f}/{f(u&~k&~h):+.3f} | t {d.mean()/(d.std()/len(d)**.5):+.2f}", flush=True); return f(u & k) - f(u & ~k)
k, u = P.learn(T, F); real = split(k, u, T.r.to_numpy(), "tight stop"); split(k, u, lr, "same picks, LIVE stop"); split(k, u, np.minimum(T.r.to_numpy(), 10), "tight, wins capped at 10R")
rg = np.random.default_rng(4); mo = T.inn.dt.to_period("M"); z = []
for _ in range(150):                                   # shuffle results of whole signal-candles, keeps clusters together
    g = T.groupby("ts").ngroup().to_numpy(); o = rg.permutation(g.max() + 1); S = T.iloc[np.argsort(o[g], kind="stable")]; Q = T.copy(); Q["r"] = S.r.to_numpy(); a, b = P.learn(Q, F); z.append(Q.r[a].mean() - Q.r[b & ~a].mean())
print(f"  luck check: split {real:+.3f}R; shuffled results give {np.mean(z):+.3f} +/- {np.std(z):.3f}, p {(1+(np.array(z)>=real).sum())/151:.3f}"); print("  leave one input out (how much of the split is left):")
for n in dict.fromkeys(N): G = F.copy(); G[:, [i for i, q in enumerate(N) if q == n]] = 0; a, b = P.learn(T, G); print(f"    without {n:<18} {T.r[a].mean()-T.r[b&~a].mean():+.3f}R")
for n in ("day", "hour"): G = np.zeros_like(F); i = [j for j, q in enumerate(N) if q == n]; G[:, i] = F[:, i]; a, b = P.learn(T, G); print(f"    ONLY {n:<5} {T.r[a].mean()-T.r[b&~a].mean():+.3f}R")
lv = V[V.inn >= T.inn[u].min()]; lk = lv.merge(T[key].assign(keep=k), on=key, how="left"); P.report("LIVE+FILTER", lk[lk["keep"] == True], lv)
