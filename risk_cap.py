#!/usr/bin/env python3
"""risk_cap.py -- PRE-REGISTERED 1 Jan 2027, before any result. Can the live 4h + 8h system's worst drop be shrunk WITHOUT giving up profit, so the
bet can be bigger? Signals, stops and exits are untouched; only how much is on at once changes. 0.085%/side plus 0.10% extra on every stop.
Money is followed candle by candle with open trades marked to market (earlier figures booked profit only at the close of a trade).
 LIVE      0.5% a trade on 4h, 0.35% on 8h, every signal
 CAP4/6/10 total OPEN RISK (entry down to the current stop; zero once the stop is past entry) held to 4% / 6% / 10% of the account. Signals on
           the same candle share whatever room is left equally. No room, no trade.
 TOP15/30  only coins that rank in the top 15 / 30 by dollar volume over the 30 days before the signal
 T30CAP6   both
JUDGED    each version is scaled to LIVE's worst drop, then yearly profit compared (caps scale with it). Two data sets:
  2023-26 (63 coins, local)   : pick at most ONE version: most profit at the same drop, must beat LIVE in both halves.
  2019-23 (59 coins, --hist)  : the pick PASSES if it beats LIVE at the same drop in both halves AND in >= 90% of 2,000 paired 3-month-block
                                resamples. One try, no retuning.
PROP ODDS for LIVE and the pick: start on every 3rd day of the real history with an empty account; +8% passes, -10% from start or -5% in a UTC day
 fails (intrabar worst case, every open trade at its worst price at once). FUNDED: same limits, 12 months, +profit withdrawn monthly.
USAGE python3 risk_cap.py | python3 risk_cap.py --hist [--pick NAME]   (--hist needs dante_st_hist.py beside it; prices cached in ~/binance_hist)
      python3 risk_cap.py --selftest   (planted cluster crashes: a cap must win there; on shuffled-independent trades it must not)"""
import os, sys, numpy as np, pandas as pd, dante_st_hist as D
SL, FEE = .001, D.SIDE_FEE
VERS = {"LIVE": (None, None), "CAP4": (4, None), "CAP6": (6, None), "CAP10": (10, None), "TOP15": (None, 15), "TOP30": (None, 30), "T30CAP6": (6, 30)}
AGG = dict(open="first", high="max", low="min", close="last", volume="sum")
def load_local():
    a = {}; b = {}
    for f in sorted(os.listdir("taker_data")):
        k = pd.read_csv(f"taker_data/{f}"); k.index = pd.to_datetime(k.open_time, unit="ms"); k = k[~k.index.duplicated()].sort_index()[list(AGG)].apply(pd.to_numeric, errors="coerce").dropna()
        x = k.resample("4h").agg(AGG).dropna(); y = k.resample("8h").agg(AGG).dropna(); c = f.split("_")[0]
        if c.startswith("1000") and os.path.exists(f"taker_data/{f[4:]}"): continue   # same coin under two names (PEPE, SHIB); fixed after the first local run
        if len(x) > 600: a[c], b[c] = x, y
    return a, b, pd.Timestamp("2025-01-05")
def load_hist():
    D.TF = "4h"; a = D.load(); D.TF = "8h"; return a, D.load(), D.SPLIT
def trade(P, i, side, stop):
    """live rules; returns R after costs, exit bar, and R locked in at the stop after each bar"""
    o, h, l, c, tr = (P[k] for k in ("o", "h", "l", "c", "tr")); n = len(c); f = i + 1
    if f >= n - 1: return None
    e = o[f]; full = (e - stop) * side
    if not (np.isfinite(e) and full > 0): return None
    lock = []; nxt = False
    for j in range(f, n):
        if nxt: px = o[j]; break
        if (l[j] <= stop) if side > 0 else (h[j] >= stop): px = (stop if j == f else (min(stop, o[j]) if side > 0 else max(stop, o[j]))) * (1 - side * SL); break
        ns = D.stop_from_line(P, j, side)
        if np.isfinite(ns) and tr[j] == side: stop = max(stop, ns) if side > 0 else min(stop, ns)
        lock.append(side * (stop - e) / full); nxt = tr[j] == -side
    else: j, px = n - 1, c[-1]
    return (side * (px - e) - 2 * FEE * e) / full, j, lock, e, full
def signals(bars, h):
    out = []
    for coin, d in bars.items():
        P = D.prep(d, d if h == 4 else RAW[coin], f"{h}h"); tr = P["tr"]; busy = -1
        dv = (d.close * d.volume).rolling(30 * 24 // h, min_periods=20).mean().to_numpy()
        for i in range(21, len(d) - 2):
            s = int(tr[i])
            if i <= busy or s == tr[i - 1] or s == 0 or tr[i - 1] == 0 or P["daily"][i] != s or not P["v"][i] > 1.5 * P["vavg"][i]: continue
            st = D.stop_from_line(P, i, s); q = trade(P, i, s, st) if np.isfinite(st) else None
            if q is None: continue
            r, busy, lock, e, full = q; out.append((coin, h, s, d.index[i] + pd.Timedelta(hours=h), d.index[busy] + pd.Timedelta(hours=h), r, lock, e, full, dv[i]))
    return out
def build(b4, b8):
    """trades plus, per trade, its mark / worst mark / risk still open on the 4h grid (index = candle close)"""
    global RAW; RAW = b4; S = signals(b4, 4) + signals(b8, 8); S.sort(key=lambda x: (x[3], x[0], x[1])); T = pd.DataFrame([x[:6] + x[7:] for x in S], columns="coin h side inn out r e full dv".split()); T["k"] = np.where(T.h == 4, .5, .35)
    G = pd.date_range(T.inn.min().floor("D"), T.out.max().ceil("D"), freq="4h"); V = {h: pd.DataFrame({c: (d.close * d.volume).rolling(720 // h, min_periods=20).mean().set_axis(d.index + pd.Timedelta(hours=h)) for c, d in b.items()}) for h, b in ((4, b4), (8, b8))}
    T["rank"] = [int((V[a.h].loc[a.inn] > a.dv).sum()) + 1 for a in T.itertuples()]; T["a"] = G.searchsorted(T.inn); T["b"] = G.searchsorted(T.out); M = []
    for a, s in zip(T.itertuples(), S):
        d = b4[a.coin]; w = d.loc[a.inn:a.out - pd.Timedelta(hours=a.h) - pd.Timedelta(hours=.5)]; L = a.b - a.a; cost = 2 * FEE * a.e / a.full
        g = w.reindex(G[a.a:a.b]); ok = a.side * (g.close.to_numpy() - a.e) / a.full - cost; lo = a.side * ((g.low if a.side > 0 else g.high).to_numpy() - a.e) / a.full - cost
        mk = pd.Series(ok).ffill().fillna(0).to_numpy().copy(); mk[-1] = a.r; wo = np.minimum(np.where(np.isfinite(lo), lo, mk), mk).copy(); wo[-1] = a.r
        if a.h == 8 and L > 1: mk[-2] = a.r if not np.isfinite(ok[-2]) else mk[-2]; wo[-2] = min(mk[-2], a.r)
        lk = np.repeat(np.r_[-1., s[6]], a.h // 4)[:L]; rk = np.maximum(0, -np.pad(lk, (0, L - len(lk)), mode="edge")); M.append((mk, wo, rk))
    return T, M, G
def sizes(T, M, ver, mult=1., sel=None):
    """weight (% of account per R) of each trade; caps are in % at mult 1 and scale with mult"""
    cap, top = VERS[ver]; w = T.k.to_numpy() * mult; idx = np.arange(len(T)) if sel is None else sel; out = np.zeros(len(T)); ok = np.ones(len(T), bool) if top is None else (T["rank"] <= top).to_numpy(); idx = idx[ok[idx]]
    if cap is None: out[idx] = w[idx]; return out
    a, b = T.a.to_numpy(), T.b.to_numpy(); live = []; p = 0
    while p < len(idx):
        q = p
        while q < len(idx) and a[idx[q]] == a[idx[p]]: q += 1
        t = a[idx[p]]; live = [i for i in live if b[i] > t]; used = sum(out[i] * M[i][2][t - a[i]] for i in live); grp = idx[p:q]; room = max(0, cap * mult - used); f = min(1, room / w[grp].sum())
        if f > .05: out[grp] = w[grp] * f; live += list(grp)
        p = q
    return out
def curve(T, M, n, w, lo=0, hi=None):
    """equity in % of the start, and its worst point inside each candle; index 0 = flat"""
    hi = n if hi is None else hi; E = np.zeros(hi - lo + 1); W = E.copy(); a, b = T.a.to_numpy(), T.b.to_numpy()
    for i in np.flatnonzero(w):
        s = a[i] - lo; L = min(b[i] - a[i], hi - a[i])
        if L <= 0: continue
        E[s + 1:s + 1 + L] += w[i] * M[i][0][:L]; W[s + 1:s + 1 + L] += w[i] * M[i][1][:L]; E[s + 1 + L:] += w[i] * T_R[i]; W[s + 1 + L:] += w[i] * T_R[i]
    return E, W
def drop(E): return (E - np.maximum.accumulate(E)).min()
def compare(T, M, G, split):
    global T_R; T_R = T.r.to_numpy(); n = len(G); yrs = n / 2190; h = G.searchsorted(split); res = {}; rg = np.random.default_rng(1); mon = (G - pd.Timedelta(hours=1)).to_period("Q"); qs = np.unique(mon, return_inverse=True)[1]; pick = rg.integers(0, qs.max() + 1, (2000, qs.max() + 1))
    def boot(E):
        d = np.diff(E); out = []; B = [d[qs == q] for q in range(qs.max() + 1)]
        for p in pick: x = np.cumsum(np.concatenate([B[q] for q in p])); out.append((x[-1], -(x - np.maximum.accumulate(np.r_[0, x])[1:]).min()))
        return np.array(out)
    for v in VERS:
        w = sizes(T, M, v); E, W = curve(T, M, n, w); dd = drop(E); q = boot(E); res[v] = dict(E=E, dd=dd, q=q[:, 0] / q[:, 1], n=(w > 0).sum(), w=w, d95=np.quantile(q[:, 1], .95)); R = res[v]; L = res["LIVE"]; s = L["dd"] / dd; R["s"] = s
        R["y"], R["y1"], R["y2"] = E[-1] * s / yrs, E[h] * s / (h / 2190), (E[-1] - E[h]) * s / ((n - h) / 2190); R["p"] = (R["q"] > L["q"]).mean()
        print(f"  {v:<8}{R['n']:5d} trades  {E[-1]/yrs:+6.1f}%/yr  worst drop {dd:6.1f}% (1-in-20: -{R['d95']:.0f}%) | at LIVE's drop: risk x{s:.2f} -> {R['y']:+6.1f}%/yr  halves {R['y1']:+.1f} / {R['y2']:+.1f}  beats LIVE in {100*R['p']:3.0f}% of resamples", flush=True)
    return res
def prop(T, M, G, ver, mult, funded=False):
    a = T.a.to_numpy(); n = len(G); day = (G - pd.Timedelta(hours=1)).floor("D"); dn = ((day - day[0]).days).to_numpy(); ok = bust = 0; days = []; pay = []; H = 2190
    for s in range(0, n - H, 18):
        sel = np.flatnonzero((a >= s) & (a < s + H)); w = sizes(T, M, ver, mult, sel); E, W = curve(T, M, n, w, s, s + H); d = dn[s:s + H]; st = np.r_[True, d[1:] != d[:-1]]; open_ = E[:-1][np.maximum.accumulate(np.where(st, np.arange(H), 0))]
        daily = W[1:] - open_ <= -5
        if not funded:
            win = np.flatnonzero(E[1:] >= 8); f = np.flatnonzero((W[1:] <= -10) | daily); x, y = (win[0] if len(win) else H), (f[0] if len(f) else H)
            if x < y: ok += 1; days.append((x + 1) / 6)
            elif y < H: bust += 1
            else: days.append(np.nan)
        else:
            out = 0.; base = 0.; dead = False
            for m in range(12):
                u = slice(m * 182, (m + 1) * 182)
                if ((W[1:][u] - base <= -10) | daily[u]).any(): dead = True; break
                g = E[1:][u][-1] - base
                if g > 0: out += g; base += g
            bust += dead; ok += not dead; pay.append(out)
    N = len(range(0, n - H, 18)); return (100 * ok / N, 100 * bust / N, np.nanmedian(days) if days else np.nan) if not funded else (100 * ok / N, np.mean(pay), np.median(pay))
def props(T, M, G, vs):
    print("\n  PROP CHALLENGE (+8% target, 10% max, 5% daily) and FUNDED year\n  version   risk 4h/8h      pass   bust  median days |  funded: alive after 12m   profit paid out, average / middle")
    for v in vs:
        for m in (.2, .3, .5, .75, 1, 1.5):
            p = prop(T, M, G, v, m); f = prop(T, M, G, v, m, True); print(f"  {v:<8} {.5*m:.2f}/{.35*m:.3f}%   {p[0]:4.0f}%  {p[1]:4.0f}%   {p[2]:5.0f}       |   {f[0]:4.0f}%       {f[1]:+5.1f}% / {f[2]:+5.1f}%", flush=True)
def compound(T, M, G, w):
    """(info) bets sized from the account at each entry, as in real life: yearly growth % and worst fall from a peak %"""
    n = len(G); E = np.ones(n + 1); A, B, r = T.a.to_numpy(), T.b.to_numpy(), T.r.to_numpy(); real = 1.; live = []; at = {}
    for i in np.flatnonzero(w): at.setdefault(A[i], []).append(i)
    for t in range(n):
        live += [(i, w[i] / 100 * E[t]) for i in at.get(t, [])]; op = 0; keep = []
        for i, s in live:
            if t == B[i] - 1: real += s * r[i]
            else: op += s * M[i][0][t - A[i]]; keep.append((i, s))
        live = keep; E[t + 1] = max(real + op, 1e-9)
    return 100 * (E[-1] ** (2190 / n) - 1), 100 * (E / np.maximum.accumulate(E) - 1).min()
def best(res):
    c = [v for v in res if v != "LIVE" and res[v]["y1"] > res["LIVE"]["y1"] and res[v]["y2"] > res["LIVE"]["y2"]]; return max(c, key=lambda v: res[v]["y"]) if c else None
def selftest():
    global T_R
    for plant in (True, False):
        w = []
        for seed in range(6):
            g = np.random.default_rng(seed); G = pd.date_range("2020", periods=2190 * 3, freq="4h"); rows = []; M = []
            for c in range(600 if plant else 1500):
                a = int(g.integers(0, len(G) - 60)); k = 1
                if plant and g.random() < .05: k = 40                     # planted: crowds of 40 that lose together
                for _ in range(k):
                    L = int(g.integers(20, 50)); r = float(g.choice([-.7, 1.2], p=[.57, .43]) if k == 1 else -.7); rows.append((a, a + L, r, .5, 1)); p = np.linspace(0, r, L); M.append((p, p, np.ones(L)))
            o = np.argsort([x[0] for x in rows], kind="stable"); T = pd.DataFrame([rows[i] for i in o], columns=["a", "b", "r", "k", "rank"]); M = [M[i] for i in o]; res = compare(T, M, G, G[len(G) // 2]); w.append(max(res[v]["p"] for v in ("CAP4", "CAP6", "CAP10")))
        print("  ==", "planted crowds (cap should win, >= 0.90):" if plant else "no crowds (should not):", np.round(w, 2), "\n")
if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    H = "--hist" in sys.argv; b4, b8, split = (load_hist if H else load_local)(); T, M, G = build(b4, b8); print(f"\n== {'2019-23 (Binance, dead coins in)' if H else '2023-26'}: {len(b4)} coins, {len(T)} trades, avg {T.r.mean():+.3f}R ==")
    res = compare(T, M, G, split); pk = sys.argv[sys.argv.index("--pick") + 1] if "--pick" in sys.argv else (None if H else best(res))
    if H and pk: R, L = res[pk], res["LIVE"]; print("\n  PRE-REGISTERED VERDICT for", pk, ":", "PASS" if R["y1"] > L["y1"] and R["y2"] > L["y2"] and R["p"] >= .9 else "REJECT")
    elif not H: print("\n  PICK to take to 2019-23:", pk)
    print("\n  COMPOUNDED, risk as % of the account at each entry:")
    for v in ("LIVE", "TOP15", "TOP30"):
        for m in (.25, .5, 1): y, d = compound(T, M, G, sizes(T, M, v, m)); print(f"  {v:<8} {.5*m:.3f}/{.35*m:.3f}%  {y:+6.1f}%/yr  worst fall {d:6.1f}%")
    props(T, M, G, ["LIVE"] + ([pk] if pk else []))
