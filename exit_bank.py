#!/usr/bin/env python3
"""exit_bank.py -- PRE-REGISTERED 1 Jan 2027, before any result. Would banking profit earlier shrink the account's drops (open trades counted) enough to
earn more at the same worst drop? Live 4h + 8h signals and stops unchanged, same costs; extra exits are decided on each 4h close and filled there.
 LIVE    trail the Supertrend line, leave on the flip (now)
 HALF15  sell half at +1.5R | HALF15BE same, rest leaves at break-even | HALF3 half at +3R | LADDER a third at +2R, a third at +4R
 TP4     everything at +4R  | LOCK once +2R was seen, leave if half of the best profit is given back
 BANK    whole book: when all open trades together show +10% of the account (at 0.5/0.35% risk, scales with risk), sell half of every open trade
JUDGED  as risk_cap.py: scaled to LIVE's worst drop. 2023-26 (61 coins) picks at most ONE: most profit at the same drop, ahead in both halves.
  2019-23: that pick PASSES if ahead in both halves AND in >= 90% of 2,000 paired quarter resamples. One try, no retuning.
PROP    challenge and funded year for LIVE and the pick, all coins and the top 30.
USAGE   python3 exit_bank.py | --hist --pick NAME | --selftest     (--hist needs risk_cap.py and dante_st_hist.py beside it)"""
import sys, numpy as np, pandas as pd, risk_cap as C
RULES = ["LIVE", "HALF15", "HALF15BE", "HALF3", "LADDER", "TP4", "LOCK", "BANK"]
def path(m, rule):
    """one trade: (value path, worst path) in R once part of it is sold at 4h closes"""
    mk, wo = m[0], m[1]; n = len(mk); q = np.ones(n); got = 0.; G = np.zeros(n); f = 1.
    first = lambda x: next(iter(np.flatnonzero(x[:-1])), None)            # never on the last mark: that is the live exit itself
    ev = []
    if rule in ("HALF15", "HALF15BE", "HALF3"):
        t = first(mk >= (3 if rule == "HALF3" else 1.5)); ev = [] if t is None else [(t, .5)]
        if rule == "HALF15BE" and t is not None:
            z = first((mk <= 0) & (np.arange(n) > t)); ev += [] if z is None else [(z, .5)]
    elif rule == "LADDER": ev = [(t, 1 / 3) for t in (first(mk >= 2), first(mk >= 4)) if t is not None]
    elif rule == "TP4": t = first(mk >= 4); ev = [] if t is None else [(t, 1.)]
    elif rule == "LOCK": pk = np.maximum.accumulate(mk); t = first((pk >= 2) & (mk <= pk / 2)); ev = [] if t is None else [(t, 1.)]
    if not ev: return mk, wo
    for t, s in ev: q[t + 1:] -= s; G[t + 1:] += s * mk[t]
    return G + q * mk, np.minimum(G + q * wo, G + q * mk)
def bank(T, M, w, lim, n):
    """book rule; returns new paths for the trades with weight"""
    a = T.a.to_numpy(); O = {}; at = {}; live = {}
    for i in np.flatnonzero(w): at.setdefault(a[i], []).append(i); O[i] = [np.ones(len(M[i][0])), np.zeros(len(M[i][0]))]
    for t in range(min(at) if at else 0, n):
        for i in at.get(t, []): live[i] = 1.
        if not live: continue
        live = {i: q for i, q in live.items() if t - a[i] < len(M[i][0]) - 1}; op = sum(w[i] * q * M[i][0][t - a[i]] for i, q in live.items())
        if op >= lim:
            for i in live: k = t - a[i]; O[i][0][k + 1:] *= .5; O[i][1][k + 1:] += live[i] * .5 * M[i][0][k]; live[i] *= .5
    N = list(M)
    for i, (q, g) in O.items(): v = g + q * M[i][0]; N[i] = (v, np.minimum(g + q * M[i][1], v), M[i][2])
    return N
def paths(T, M, rule): return M if rule in ("LIVE", "BANK") else [path(m, rule) + (m[2],) for m in M]
def curve(T, M, n, w, rule, mult=1., lo=0, hi=None):
    if rule == "BANK": M = bank(T, M, w, 10 * mult, n if hi is None else hi)
    C.T_R = np.array([m[0][-1] for m in M]); return C.curve(T, M, n, w, lo, hi)
def compare(T, M, G, split, quiet=False):
    n = len(G); yrs = n / 2190; h = G.searchsorted(split); res = {}; rg = np.random.default_rng(1); qs = np.unique((G - pd.Timedelta(hours=1)).to_period("Q"), return_inverse=True)[1]; K = qs.max() + 1; pick = rg.integers(0, K, (2000, K)); w = T.k.to_numpy(float)
    for v in RULES:
        P = paths(T, M, v); E, W = curve(T, P, n, w, v); d = np.diff(E); B = [d[qs == q] for q in range(K)]; z = []
        for p in pick: x = np.cumsum(np.concatenate([B[q] for q in p])); z.append(x[-1] / -(x - np.maximum.accumulate(np.r_[0, x])[1:]).min())
        dd = C.drop(E); R = res[v] = dict(P=P, dd=dd, z=np.array(z)); L = res["LIVE"]; s = L["dd"] / dd; R["y"], R["y1"], R["y2"] = E[-1] * s / yrs, E[h] * s / (h / 2190), (E[-1] - E[h]) * s / ((n - h) / 2190); R["p"] = (R["z"] > L["z"]).mean()
        if not quiet: print(f"  {v:<9} avg {C.T_R.mean():+.3f}R {E[-1]/yrs:+6.1f}%/yr  worst drop {dd:6.1f}% | at LIVE's drop: risk x{s:.2f} -> {R['y']:+6.1f}%/yr  halves {R['y1']:+.1f} / {R['y2']:+.1f}  beats LIVE in {100*R['p']:3.0f}% of resamples", flush=True)
    return res
def prop(T, P, G, rule, top, mult):
    a = T.a.to_numpy(); n = len(G); day = (G - pd.Timedelta(hours=1)).floor("D"); dn = ((day - day[0]).days).to_numpy(); H = 2190; ok = bust = alive = N = 0; days = []; pay = []; good = np.ones(len(T), bool) if top is None else (T["rank"] <= top).to_numpy()
    for s in range(0, n - H, 18):
        w = np.where((a >= s) & (a < s + H) & good, T.k.to_numpy() * mult, 0.); E, W = curve(T, P, n, w, rule, mult, s, s + H); d = dn[s:s + H]; st = np.r_[True, d[1:] != d[:-1]]; daily = W[1:] - E[:-1][np.maximum.accumulate(np.where(st, np.arange(H), 0))] <= -5; N += 1
        x, y = np.flatnonzero(E[1:] >= 8), np.flatnonzero((W[1:] <= -10) | daily); x = x[0] if len(x) else H; y = y[0] if len(y) else H
        if x < y: ok += 1; days.append((x + 1) / 6)
        elif y < H: bust += 1
        out = base = 0.; dead = False
        for m in range(12):
            u = slice(m * 182, (m + 1) * 182)
            if ((W[1:][u] - base <= -10) | daily[u]).any(): dead = True; break
            g = E[1:][u][-1] - base
            if g > 0: out += g; base += g
        alive += not dead; pay.append(out)
    return 100 * ok / N, 100 * bust / N, np.median(days) if days else np.nan, 100 * alive / N, np.mean(pay), np.median(pay)
def props(T, res, G, vs):
    print("\n  PROP (+8% target, 10% max, 5% daily)\n  exit      coins   risk 4h/8h     pass  bust  median days | funded: alive 12m   paid out average / middle   on $200k, average")
    for v in vs:
        for top in (None, 30):
            for m in (.2, .3, .4, .5): p = prop(T, res[v]["P"], G, v, top, m); print(f"  {v:<9} {'all' if top is None else 'top30':<6} {.5*m:.2f}/{.35*m:.3f}%  {p[0]:4.0f}% {p[1]:4.0f}%  {p[2]:5.0f}      |   {p[3]:4.0f}%       {p[4]:+5.1f}% / {p[5]:+5.1f}%     ${p[4]*2000:,.0f}", flush=True)
def best(res):
    c = [v for v in RULES[1:] if res[v]["y1"] > res["LIVE"]["y1"] and res[v]["y2"] > res["LIVE"]["y2"]]; return max(c, key=lambda v: res[v]["y"]) if c else None
def selftest():
    for plant in (True, False):
        o = []
        for seed in range(4):
            g = np.random.default_rng(seed); G = pd.date_range("2020", periods=6570, freq="4h"); rows = []; M = []
            for _ in range(160):                                          # crowds of 12 trades sharing one market move
                a = int(g.integers(0, 6480)); L = 60; mk = g.normal(.01, .22, L).cumsum()
                if plant and g.random() < .5: mk = np.r_[np.linspace(0, 4.5, 40), np.linspace(4.5, -.5, 20)]   # planted: big open profit, all handed back
                for _ in range(12): x = mk + g.normal(0, .1, L); rows.append((a, a + L, x[-1], .5)); M.append((x, x, np.ones(L)))
            i = np.argsort([r[0] for r in rows], kind="stable"); T = pd.DataFrame([rows[k] for k in i], columns=["a", "b", "r", "k"]); res = compare(T, [M[k] for k in i], G, G[3285], True); o.append({v: round(res[v]["p"], 2) for v in RULES[1:]})
        print("planted give-backs (banking must win):" if plant else "plain random walk with drift (must not reach 0.90 as a rule):"); [print("  ", x) for x in o]
if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    H = "--hist" in sys.argv; b4, b8, split = (C.load_hist if H else C.load_local)(); T, M, G = C.build(b4, b8); print(f"\n== EXITS, {'2019-23 (never seen by these)' if H else '2023-26'}: {len(b4)} coins, {len(T)} trades ==")
    res = compare(T, M, G, split); pk = sys.argv[sys.argv.index("--pick") + 1] if "--pick" in sys.argv else (None if H else best(res)); L = res["LIVE"]
    if H and pk: R = res[pk]; print("\n  PRE-REGISTERED VERDICT for", pk, ":", "PASS" if R["y1"] > L["y1"] and R["y2"] > L["y2"] and R["p"] >= .9 else "REJECT")
    elif not H: print("\n  PICK to take to 2019-23:", pk)
    props(T, res, G, ["LIVE"] + ([pk] if pk else []))
