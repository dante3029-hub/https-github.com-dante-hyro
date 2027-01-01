#!/usr/bin/env python3
"""
helix_glass1.py -- HELIX experiment 1, "GLASS GATE". PRE-REGISTERED 1 Jan 2027, committed before any real-data run.

QUESTION   On Hyperliquid every wallet's trades are public. Do wallets that picked coins well in the past keep picking
           well over the next 3 DAYS, so that their fresh buying and selling tells us something price does not?
           (Published work finds wallet skill lasting at ~10-second horizons, far too small to pay our fees. Days is
           the gap.) If the answer is no, every wallet-based idea at our speed is dead and we stop.

COLLECT    Public API only: no keys, no orders, read-only. Random sample of leaderboard wallets, chosen WITHOUT looking
           at their profit (only all-time volume >= $100k), so losers are in. Window: the last 180 full UTC days.
           Wallets with >= 9,500 fills in the window are dropped (the API only keeps the last 10,000; mostly bots).
           Fills are boiled down to one line per wallet/day/coin. Resumable: run it again and it carries on.
ANALYSE    x[w,d,c]  wallet's net buying of coin c on day d / its total traded that day (-1..1). Forced (liquidation)
                     fills are left out. Wallets with near-identical flow (corr > 0.9) are merged: same owner / copier.
           Z[d,c]    return from the open of d+1 to the open of d+4, minus the average coin, / the coin's 30-day vol.
           skill     for wallet w on day t: sum(s)/sqrt(sum(s^2)), s[w,d] = sum_c x*Z, using ONLY days d <= t-3
                     (their 3-day result is already known on day t). Needs >= 15 active days.
           signal    top 20% of wallets by skill: their summed flow over the last 3 days, per coin, with the coin's own
                     3-day and 21-day return regressed out (otherwise this is just momentum in a costume).
           score     daily rank correlation (IC) of the signal with Z, averaged over the test days (day 60 onwards).
NULLS      N1 (is it real?)   coin labels and timing of the future returns are scrambled and the WHOLE pipeline re-run,
                              wallet selection included, 1,000 times.
           N2 (is it skill?)  random wallet groups of the same size instead of the top 20%, 500 times.
PASS       all four: N1 p < 0.01; N2 p < 0.05; IC > 0 in both halves of the test days; >= 100 usable wallets a day
           (median; fewer = INCONCLUSIVE). One primary test. Everything marked (info) cannot pass or rescue anything.
HOLDOUT    every day after the collection date. Used once, only if this passes.
LIMITS     Wallets not on the leaderboard are missing. ~120 test days: small effects can be missed (see --power).

USAGE      python3 helix_glass1.py collect [--wallets 3000] [--rate 600]   several hours; weight/min, Hyperliquid's cap is 1200
           python3 helix_glass1.py analyse                                  a few minutes
           python3 helix_glass1.py --selftest | --power                     fake markets, no internet
"""
import argparse, csv, json, math, os, sys, time, urllib.error, urllib.request
import numpy as np, pandas as pd

API = "https://api.hyperliquid.xyz/info"
BOARD = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
OUT = "glass_data"
DAY = 86_400_000
WINDOW, N_COINS, H, LOOK, MIN_ACTIVE, TEST_FROM, TOP = 180, 40, 3, 3, 15, 60, 0.20
MAX_FILLS, MIN_VLM, FEE = 9500, 100_000, 0.00085


# ============================================================================ collector
class Client:
    """Rate-limited reader. Spends at most `rate` weight a minute, backs off on 429 and network errors."""
    def __init__(self, rate): self.rate, self.next_ok = rate, time.time()

    def _spend(self, w): self.next_ok = max(self.next_ok, time.time()) + 60.0 * w / self.rate

    def post(self, body, per_item=20):
        for k in range(8):
            wait = self.next_ok - time.time()
            if wait > 0: time.sleep(wait)
            self._spend(20)
            try:
                rq = urllib.request.Request(API, json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(rq, timeout=45) as r: js = json.load(r)
                if isinstance(js, list): self._spend(len(js) / per_item)
                return js
            except urllib.error.HTTPError as e:
                if e.code in (400, 422): raise
                time.sleep(min(120, 10 * 2 ** k) if e.code == 429 else 3 * (k + 1))
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                time.sleep(3 * (k + 1))
        raise RuntimeError(f"Hyperliquid API keeps failing on {body.get('type')}")


def write_json(path, obj):
    with open(path + ".tmp", "w") as f: json.dump(obj, f)
    os.replace(path + ".tmp", path)


def read_wallet(api, user, t0, t1, universe):
    """-> (status, rows). rows = (day, coin, net $, gross $, forced $) ; coin '_' collects perps outside the universe."""
    agg, seen, start, total = {}, set(), t0, 0
    while True:
        page = api.post(dict(type="userFillsByTime", user=user, startTime=start, endTime=t1 - 1))
        if not isinstance(page, list): return "bad", []
        fresh = [f for f in page if (f["tid"], f["oid"]) not in seen]
        for f in fresh:
            seen.add((f["tid"], f["oid"])); coin = f["coin"]
            if coin.startswith("@") or "/" in coin: continue                       # spot
            usd = float(f["px"]) * float(f["sz"]); sgn = 1 if f["side"] == "B" else -1
            liq = f.get("liquidation") or {}
            forced = str(liq.get("liquidatedUser", "")).lower() == user.lower()
            a = agg.setdefault(((f["time"] - t0) // DAY, coin if coin in universe else "_"), [0.0, 0.0, 0.0])
            if forced: a[2] += sgn * usd
            else: a[0] += sgn * usd; a[1] += usd
        total += len(fresh)
        if total >= MAX_FILLS: return "too_active", []
        if len(page) < 2000 or not fresh: break
        last = max(f["time"] for f in page)
        if total <= 2000 and (last - page[0]["time"]) * 5 < 0.5 * (t1 - page[0]["time"]): return "too_active", []
        start = last
    return ("ok" if agg else "idle"), [(d, c, *v) for (d, c), v in sorted(agg.items())]


def collect(n_wallets, rate):
    os.makedirs(OUT, exist_ok=True); api = Client(rate); mp = f"{OUT}/meta.json"
    if os.path.exists(mp): meta = json.load(open(mp))
    else:
        t1 = int(time.time() * 1000) // DAY * DAY; t0 = t1 - WINDOW * DAY
        m, ctx = api.post(dict(type="metaAndAssetCtxs"))
        u = [(float(c.get("dayNtlVlm") or 0), a["name"]) for a, c in zip(m["universe"], ctx) if not a.get("isDelisted")]
        coins = [c for _, c in sorted(u, reverse=True)[:N_COINS]]
        print("downloading the leaderboard (about 40 MB)...", flush=True)
        with urllib.request.urlopen(BOARD, timeout=300) as r: rows = json.load(r)["leaderboardRows"]
        elig = sorted(x["ethAddress"] for x in rows if float(dict(x["windowPerformances"])["allTime"]["vlm"]) >= MIN_VLM)
        order = np.random.default_rng(20270101).permutation(len(elig))
        meta = dict(t0=t0, t1=t1, coins=coins, board=len(rows), eligible=len(elig), wallets=[elig[i] for i in order[:20000]])
        write_json(mp, meta); print(f"{len(rows)} wallets on the board, {len(elig)} eligible; random order fixed", flush=True)
    t0, t1, coins = meta["t0"], meta["t1"], meta["coins"]
    if not os.path.exists(f"{OUT}/prices.csv"):
        px, fund = {}, {}
        for c in coins:
            k = api.post(dict(type="candleSnapshot", req=dict(coin=c, interval="1d", startTime=t0 - 60 * DAY, endTime=t1 + DAY)), 60)
            px[c] = pd.Series({int(b["t"]): float(b["o"]) for b in k})
            s, acc = t0, {}
            while s < t1:
                p = api.post(dict(type="fundingHistory", coin=c, startTime=s, endTime=t1))
                if not p: break
                for z in p: acc[(z["time"] // DAY) * DAY] = acc.get((z["time"] // DAY) * DAY, 0.0) + float(z["fundingRate"])
                if p[-1]["time"] + 1 <= s: break
                s = p[-1]["time"] + 1
            fund[c] = pd.Series(acc); print(f"  prices + funding {c}", flush=True)
        pd.DataFrame(fund).sort_index().to_csv(f"{OUT}/funding.csv")
        pd.DataFrame(px).sort_index().to_csv(f"{OUT}/prices.csv")
    done = {}
    if os.path.exists(f"{OUT}/status.csv"):
        done = {r[0]: r[1] for r in csv.reader(open(f"{OUT}/status.csv")) if len(r) == 2}
    todo = [w for w in meta["wallets"][:n_wallets] if w not in done]; uni = set(coins); began = time.time()
    print(f"{len(done)} wallets done, {len(todo)} to go", flush=True)
    with open(f"{OUT}/flows.csv", "a", newline="") as ff, open(f"{OUT}/status.csv", "a", newline="") as fs:
        wf, ws = csv.writer(ff), csv.writer(fs)
        for i, w in enumerate(todo, 1):
            try: st, rows = read_wallet(api, w, t0, t1, uni)
            except urllib.error.HTTPError: st, rows = "bad", []
            for r in rows: wf.writerow([w, r[0], r[1], f"{r[2]:.2f}", f"{r[3]:.2f}", f"{r[4]:.2f}"])
            ff.flush(); ws.writerow([w, st]); fs.flush(); done[w] = st
            if i % 50 == 0:
                left = (time.time() - began) / i * (len(todo) - i) / 3600
                print(f"  {i}/{len(todo)}  ok {sum(v == 'ok' for v in done.values())}  about {left:.1f} h left", flush=True)
    print("COLLECTED:", pd.Series(done).value_counts().to_dict(), "-> now run: python3 helix_glass1.py analyse")


# ============================================================================ analysis
def ranks(A):
    """row-wise average ranks, centred; NaN stays NaN."""
    R = pd.DataFrame(A).rank(axis=1).to_numpy(float)
    return R - np.nanmean(R, axis=1, keepdims=True)


def merge_clones(X, cut=0.9):
    F = X.reshape(len(X), -1).astype(np.float32); nz = np.linalg.norm(F, axis=1); F = F / np.where(nz > 0, nz, 1)[:, None]
    C = F @ F.T; keep = []; gone = np.zeros(len(X), bool)
    for i in np.argsort(-nz):
        if gone[i] or nz[i] == 0: continue
        keep.append(i); gone |= C[i] > cut
    return np.sort(np.array(keep, int))


class Lab:
    """X: wallets x days x coins flow. P: opens, rows = window days -60 .. D+H+1 aligned so P[off+d] = open of day d."""
    def __init__(s, X, P, off):
        s.X = X.astype(np.float32); W, D, C = X.shape; s.D, s.C = D, C
        L = np.log(P); r1 = np.vstack([np.full((1, C), np.nan), np.diff(L, axis=0)])
        vol = pd.DataFrame(r1).rolling(30, min_periods=20).std().to_numpy()
        g = lambda M, k: M[np.clip(off + np.arange(D) + k, 0, len(M) - 1)]
        okay = (off + np.arange(D) + 1 + H) < len(P)
        s.raw = np.where(okay[:, None], g(P, 1 + H) / g(P, 1) - 1, np.nan)
        ex = s.raw - np.nanmean(s.raw, axis=1, keepdims=True)
        s.Z = np.clip(ex / (g(vol, 1) * math.sqrt(H)), -5, 5)                      # vol known at the open of d+1
        past = [ranks(g(L, 1) - g(L, 1 - k)) for k in (3, 21)]
        s.past = np.nan_to_num(np.stack(past, 2))
        s.active = np.abs(s.X).sum(2) > 0
        cs = np.cumsum(s.X, axis=1); s.X3 = cs.copy(); s.X3[:, LOOK:] -= cs[:, :-LOOK]
        s.nact = np.cumsum(s.active, axis=1)
        s.days = np.array([t for t in range(TEST_FROM, D) if np.isfinite(s.Z[t]).sum() >= 12])
        s.elig = s.nact[:, s.days - H] >= MIN_ACTIVE
        s.proj = []
        for t in s.days:
            A = np.c_[np.ones(C), s.past[t]]; s.proj.append(np.eye(C) - A @ np.linalg.pinv(A))

    def skill(s, Z):
        z = np.nan_to_num(Z).astype(np.float32)
        d = np.einsum("wdc,dc->wd", s.X, z, optimize=True)
        return (np.cumsum(d, 1) / np.sqrt(np.cumsum(d * d, 1) + 1e-9))[:, s.days - H]

    def signal(s, score, lo=False):
        q = np.where(s.elig, -score if lo else score, -np.inf); k = np.maximum(1, np.round(TOP * s.elig.sum(0)).astype(int))
        o = np.argsort(-q, axis=0); m = np.zeros(q.shape, np.float32)
        for j in range(q.shape[1]): m[o[:k[j], j], j] = 1
        m *= s.elig
        S = ranks(np.einsum("wt,wtc->tc", m, s.X3[:, s.days], optimize=True))
        return np.stack([p @ v for p, v in zip(s.proj, S)])

    def ic(s, S, Z):
        out = np.zeros(len(S)); R = ranks(Z[s.days])
        for j in range(len(S)):
            g = np.isfinite(R[j]); a, b = S[j][g] - S[j][g].mean(), R[j][g] - R[j][g].mean()
            n = math.sqrt((a @ a) * (b @ b)); out[j] = (a @ b) / n if n > 1e-9 else 0.0
        return out

    def scramble(s, rg):
        """future returns with coin labels and timing broken, their own structure kept"""
        good = np.flatnonzero(np.isfinite(s.Z).sum(1) >= 12); k = rg.integers(10, len(good) - 10)
        Z = np.full_like(s.Z, np.nan); Z[good] = np.roll(s.Z[good], k, axis=0)[:, rg.permutation(s.C)]; return Z

    def test(s, n1=1000, n2=500, seed=1):
        rg = np.random.default_rng(seed); sk = s.skill(s.Z); S = s.signal(sk); ic = s.ic(S, s.Z); m = ic.mean(); h = len(ic) // 2
        a = np.empty(n1); b = np.empty(n2)
        for i in range(n1): Z = s.scramble(rg); a[i] = s.ic(s.signal(s.skill(Z)), Z).mean()
        for i in range(n2): b[i] = s.ic(s.signal(np.repeat(rg.random(len(s.X))[:, None], len(s.days), 1)), s.Z).mean()
        r = dict(ic=m, h1=ic[:h].mean(), h2=ic[h:].mean(), p1=(1 + (a >= m).sum()) / (n1 + 1), p2=(1 + (b >= m).sum()) / (n2 + 1),
                 need=np.quantile(a, 0.99), rand=b.mean(), wallets=int(np.median(s.elig.sum(0))), days=len(ic), S=S, sk=sk)
        r["pass"] = r["p1"] < 0.01 and r["p2"] < 0.05 and r["h1"] > 0 and r["h2"] > 0
        r["verdict"] = "INCONCLUSIVE (too few wallets)" if r["wallets"] < 100 else "PASS" if r["pass"] else "REJECT"
        return r


def persistence(lab, rg):
    z = np.nan_to_num(lab.Z).astype(np.float32); d = np.einsum("wdc,dc->wd", lab.X, z, optimize=True); m = lab.D // 2
    f = lambda q: q.sum(1) / np.sqrt((q * q).sum(1) + 1e-9)
    ok = (lab.active[:, :m - H].sum(1) >= MIN_ACTIVE) & (lab.active[:, m:].sum(1) >= MIN_ACTIVE)
    if ok.sum() < 30: return np.nan, np.nan, int(ok.sum())
    a, b = (pd.Series(f(q[ok])).rank().to_numpy() for q in (d[:, :m - H], d[:, m:]))
    r = np.corrcoef(a, b)[0, 1]; nul = [np.corrcoef(a, rg.permutation(b))[0, 1] for _ in range(2000)]
    return r, (1 + np.sum(np.array(nul) >= r)) / 2001, int(ok.sum())


def analyse():
    meta = json.load(open(f"{OUT}/meta.json")); coins = meta["coins"]; t0 = meta["t0"]
    f = pd.read_csv(f"{OUT}/flows.csv", names=["w", "d", "c", "net", "gross", "forced"]).drop_duplicates(["w", "d", "c"])
    st = pd.read_csv(f"{OUT}/status.csv", names=["w", "s"]); ok = set(st.w[st.s == "ok"]); f = f[f.w.isin(ok)]
    print(f"\n== GLASS GATE ==  {len(st)} wallets sampled {st.s.value_counts().to_dict()}, of {meta['eligible']} eligible")
    tot = f.groupby(["w", "d"]).gross.sum().rename("tot").reset_index(); f = f.merge(tot, on=["w", "d"])
    g = f[(f.c != "_") & (f.tot > 0)]; ws = sorted(g.w.unique()); wi = {w: i for i, w in enumerate(ws)}; ci = {c: i for i, c in enumerate(coins)}
    X = np.zeros((len(ws), WINDOW, len(coins)), np.float32)
    X[g.w.map(wi).to_numpy(), g.d.to_numpy(int), g.c.map(ci).to_numpy()] = (g.net / g.tot).to_numpy()
    keep = merge_clones(X); print(f"  {len(ws)} wallets traded; {len(ws) - len(keep)} merged as copies of another wallet")
    px = pd.read_csv(f"{OUT}/prices.csv", index_col=0)[coins].reindex([t0 + k * DAY for k in range(-60, WINDOW + 1)])
    lab = Lab(X[keep], px.to_numpy(float), 60); r = lab.test()
    print(f"  {r['days']} test days, {len(coins)} coins, {r['wallets']} usable wallets a day (median)")
    print(f"  PRIMARY  top-20% wallets, 3-day IC {r['ic']:+.4f}  halves {r['h1']:+.4f} / {r['h2']:+.4f}  | N1 scrambled p {r['p1']:.4f} "
          f"(needs about {r['need']:+.4f})  | N2 random wallets {r['rand']:+.4f}, p {r['p2']:.4f}")
    pr, pp, pn = persistence(lab, np.random.default_rng(5))
    print(f"  (info) wallet skill, 1st half vs 2nd half of the window: rank corr {pr:+.3f}, p {pp:.3f}, {pn} wallets")
    lo = lab.ic(lab.signal(r["sk"], lo=True), lab.Z); al = lab.ic(lab.signal(np.zeros_like(r["sk"])), lab.Z)
    print(f"  (info) worst-20% wallets IC {lo.mean():+.4f} (negative = fade them)")
    fu = pd.read_csv(f"{OUT}/funding.csv", index_col=0).reindex(columns=coins).reindex([t0 + k * DAY for k in range(WINDOW + H + 1)]).fillna(0).to_numpy()
    pnl = []
    for S, t in zip(r["S"], lab.days):
        g_ = np.flatnonzero(np.isfinite(lab.raw[t])); o = g_[np.argsort(S[g_])]; fc = fu[t + 1:t + 1 + H].sum(0); q = lab.raw[t] - fc
        pnl.append(q[o[-5:]].mean() - q[o[:5]].mean() - 4 * FEE)
    pnl = np.array(pnl); nt = pnl[::H]
    print(f"  (info) long top 5 / short bottom 5, 3-day hold, after fees and funding: {pnl.mean()*100:+.2f}% a trade, t {nt.mean()/(nt.std(ddof=1)/math.sqrt(len(nt))):+.2f}")
    fo = f.forced.abs().sum(); print(f"  (info) forced (liquidated) share of sampled volume: {100*fo/(fo+f.gross.sum()):.2f}%")
    print(f"\n  PRE-REGISTERED VERDICT: {r['verdict']}")


# ============================================================================ fake markets
def fake(rg, W=500, D=WINDOW, C=N_COINS, informed=0.0, edge=0.0):
    """Coins with a common factor and weak momentum. Wallets: momentum chasers, faders, noise, a clone family.
    `informed` share of wallets lean their flow towards the true next-3-day return with strength `edge`."""
    n = 60 + D + 1; f = rg.normal(0, 0.02, n); e = rg.standard_t(4, (n, C)) * 0.025
    for t in range(1, n): e[t] += 0.05 * e[t - 1]
    r = f[:, None] * rg.uniform(0.6, 1.4, C) + e; P = np.exp(np.cumsum(r, 0)) * 10; L = np.log(P)
    X = np.zeros((W, D, C), np.float32); kind = rg.choice(3, W, p=[0.4, 0.2, 0.4]); inf = rg.random(W) < informed; rate = rg.uniform(0.15, 0.9, W)
    zs = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    for d in range(D):
        now = 60 + d + 1; mom = zs(L[min(now, n - 1)] - L[now - 10]); fut = zs(L[min(now + H, n - 1)] - L[min(now, n - 1)])
        for w in np.flatnonzero(rg.random(W) < rate):
            tilt = {0: 0.8, 1: -0.8, 2: 0.0}[kind[w]] * mom + (edge * fut if inf[w] and now + H < n else 0)
            pick = rg.choice(C, rg.integers(1, 5), replace=False); v = tilt[pick] + rg.normal(0, 1, len(pick)); X[w, d, pick] = v / (np.abs(v).sum() * rg.uniform(1, 1.5))
    X[:12] = X[0] * rg.uniform(0.9, 1.0, (12, 1, 1)); return X, P


def world(seed, n1, n2, **k):
    X, P = fake(np.random.default_rng(seed), **k); return Lab(X[merge_clones(X)], P, 60).test(n1, n2, seed)


def mock_collector():
    """collector against a fake API: paging, duplicates, liquidation, spot, other perps, bots."""
    t0, mk = 0, lambda i, t, **k: dict(dict(coin="BTC", px="100", sz="1", side="B", time=t, tid=i, oid=i, dir="Open Long"), **k)
    base = [mk(i, i * DAY // 40) for i in range(4500)]
    base += [mk(9001, 5 * DAY, side="A", liquidation=dict(liquidatedUser="0xME")), mk(9002, 5 * DAY, side="A", liquidation=dict(liquidatedUser="0xyou")),
             mk(9003, 5 * DAY, coin="@107"), mk(9004, 5 * DAY, coin="xyz:NVDA")]; base.sort(key=lambda f: f["time"])
    class A:
        def __init__(s, f): s.f = f
        def post(s, b): return [f for f in s.f if b["startTime"] <= f["time"] <= b["endTime"]][:2000]
    st, rows = read_wallet(A(base), "0xme", t0, WINDOW * DAY, {"BTC"}); gross = sum(r[3] for r in rows); d5 = {r[1]: r for r in rows if r[0] == 5}
    good = st == "ok" and gross == 4502 * 100 and d5["BTC"][2] == 3900 and d5["BTC"][4] == -100 and "_" in d5
    bot = read_wallet(A([mk(i, i * 60_000) for i in range(30000)]), "0xb", t0, WINDOW * DAY, {"BTC"})[0] == "too_active"
    print(f"  collector: paging/dedupe/liquidation/spot {'ok' if good else 'FAILED'}; bot skipped {'ok' if bot else 'FAILED'}"); return good and bot


def selftest():
    ok = mock_collector(); fp, ps = 0, []
    for s in range(24):
        r = world(100 + s, 200, 100); fp += r["pass"]; ps.append(r["p1"])
    print(f"  24 markets with NO skilled wallets: {fp} passed (want 0-1); median p {np.median(ps):.2f} (want about 0.5)"); ok &= fp <= 1
    r = world(7, 200, 100, informed=0.15, edge=0.5); print(f"  skilled wallets planted: IC {r['ic']:+.3f}, p1 {r['p1']:.3f}, p2 {r['p2']:.3f} -> {r['verdict']} (want PASS)"); ok &= bool(r["pass"])
    X, P = fake(np.random.default_rng(8), informed=0.15, edge=0.5); a = Lab(X, P, 60); cut = 120; P2 = P.copy(); P2[60 + cut + 2:] *= np.random.default_rng(1).uniform(0.5, 2, P2[60 + cut + 2:].shape)
    X2 = X.copy(); X2[:, cut + 1:] = 0; b = Lab(X2, P2, 60); i = list(a.days).index(cut)
    same = np.allclose(a.signal(a.skill(a.Z))[i], b.signal(b.skill(b.Z))[i]); print(f"  future tampered with, day-{cut} signal unchanged: {'ok' if same else 'LEAK'}"); ok &= same
    print("  SELFTEST", "OK" if ok else "FAILED"); return ok


def power():
    print("  chance of passing when 15% of wallets really are skilled (12 fake markets each):")
    for e in (0.1, 0.2, 0.3, 0.5):
        rs = [world(500 + s, 200, 100, informed=0.15, edge=e) for s in range(12)]
        print(f"    strength {e:.1f}: average IC {np.mean([r['ic'] for r in rs]):+.3f}  passes {sum(r['pass'] for r in rs)}/12", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", nargs="?"); ap.add_argument("--wallets", type=int, default=3000)
    ap.add_argument("--rate", type=int, default=600); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--power", action="store_true")
    a = ap.parse_args()
    if a.selftest: sys.exit(0 if selftest() else 1)
    elif a.power: power()
    elif a.mode == "collect": collect(a.wallets, min(a.rate, 1000))
    elif a.mode == "analyse": analyse()
    else: ap.print_help()
