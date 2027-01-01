#!/usr/bin/env python3
"""helix_quantum2.py -- HELIX exp 3, PRE-REGISTERED 1 Jan 2027 before any real-data run. Four quantum methods, four jobs. Each
must beat an ordinary rival given the same inputs. Counting exp 2 this is quantum try 2-5, so the bar is t > 2.8.
A MEMORY   quantum reservoir: each coin's daily inputs are fed one day at a time into a 6-qubit open system that keeps a fading
           memory (2 input qubits are reset every day). Predict the 10-DAY return across coins (longer hold = fewer fees).
           Rival LIN = the 8 inputs plus their 3/10/30-day averages. Same walk-forward/fees as exp 2 (long 6 / short 6).
           PASS: IC beats LIN t > 2.8 and both halves; net > 0 both halves, t > 2.8.
B FILTER   quantum kernel (8-qubit state overlap) predicts the R of each Supertrend trade (4h+8h, live rules, new exit) from what is
           known at the signal. Keep trades predicted above the training median. Trained only on trades already CLOSED.
           Rivals: ordinary RBF kernel, linear. PASS: kept minus dropped R t > 2.8 (months), > 0 both halves, and kept avg R
           above both rivals' in both halves.
C ENTROPY  von Neumann entropy of the coin correlation matrix (60 days), its 10-day change, and the quantum Jensen-Shannon distance
           between the last 30 days and the 30 before. Predict next-7-day market volatility. Rival: past 5/20/60-day vol.
           PASS: out-of-sample error lower, t > 2.8, both halves. (A risk gauge, not a trade.)
D ANNEAL   simulated quantum annealing picks the 6 longs / 6 shorts that keep momentum score but cut shared risk, weekly.
           Rivals: plain top/bottom 6, and an ordinary swap search on the same goal. PASS: weekly net return at equal
           volatility beats plain with t > 2.8 and both halves.
USAGE  python3 helix_quantum2.py [--null|--plant]    --null scrambles every target first: nothing may pass.
       --plant (A, B only) replaces targets with noise + a pattern needing memory x interaction: QNT should see it."""
import sys, numpy as np, pandas as pd, numba as nb
import helix_quantum as Q
BAR, NULL, PLANT = 2.8, "--null" in sys.argv, "--plant" in sys.argv; RG = np.random.default_rng(77)
I2, SX, SZ = np.eye(2), np.array([[0, 1], [1, 0]]), np.diag([1, -1])
def op(ms, q):
    o = np.eye(1)
    for i in range(q): o = np.kron(o, ms.get(i, I2))
    return o
def reservoir(seq, q=6, tau=(0.6, 2.0), seed=9):
    """seq: days x coins x 8 in -1..1 (0 = missing) -> readings per day and coin. Day d's reading uses days <= d only."""
    rg = np.random.default_rng(seed); T, C, _ = seq.shape; n = 2 ** q; out = []
    RO = [op({i: SZ}, q) for i in range(q)] + [op({i: SX}, q) for i in range(q)] + [op({i: SZ, j: SZ}, q) for i in range(q) for j in range(i + 1, q)]
    RO = np.stack(RO).reshape(len(RO), -1).astype(np.complex64)
    for tt in tau:
        Hm = sum(rg.uniform(-1, 1) * op({i: SX, j: SX}, q) for i in range(q) for j in range(i + 1, q)) + sum(rg.uniform(.5, 1.5) * op({i: SZ}, q) for i in range(q))
        w, v = np.linalg.eigh(Hm); U = ((v * np.exp(-1j * w * tt)) @ v.T).astype(np.complex64); Ud = U.conj().T; mix = rg.uniform(-1, 1, (8, 4)) * .6
        rho = np.broadcast_to(np.eye(n, dtype=np.complex64) / n, (C, n, n)).copy(); res = np.empty((T, C, len(RO)), np.float32)
        for t in range(T):
            a = seq[t] @ mix * np.pi / 2 + np.pi / 4; s = []
            for k in (0, 2):
                psi = np.stack([np.cos(a[:, k]), np.sin(a[:, k]) * np.exp(1j * a[:, k + 1])], 1); s.append(np.einsum("ci,cj->cij", psi, psi.conj()))
            inn = np.einsum("cij,ckl->cikjl", *s).reshape(C, 4, 4); rest = np.einsum("caibi->cab", rho.reshape(C, 4, n // 4, 4, n // 4).transpose(0, 2, 1, 4, 3))
            rho = np.einsum("cij,ckl->cikjl", inn, rest).reshape(C, n, n).astype(np.complex64); rho = U @ rho @ Ud
            res[t] = np.einsum("cn,kn->ck", rho.transpose(0, 2, 1).reshape(C, -1), RO, optimize=True).real
        assert abs(np.trace(rho[0]).real - 1) < 1e-2; out.append(res)
    return np.concatenate(out, 2)
def cl_t(x, ts):
    m = pd.Series(x).groupby(pd.PeriodIndex(ts, freq="M").astype(str).to_numpy()).mean(); return m.mean() / (m.std() / np.sqrt(len(m)))

def test_a(raw):
    Q.H, Q.GAP = 10, 11; nw0 = Q.nw; Q.nw = lambda x, L=15: nw0(x, L)
    X, y, rr, di, ci, idx, _ = Q.build(*raw); T, C = len(idx), raw[0].shape[1]; seq = np.zeros((T, C, 8)); seq[di, ci] = X; R = reservoir(seq)[di, ci]
    sm = [pd.DataFrame(seq.reshape(T, -1)).ewm(span=s).mean().to_numpy().reshape(T, C, 8)[di, ci] for s in (3, 10, 30)]
    if NULL: p = RG.permutation(len(y)); y, rr = y[p], rr[p] * 0 + y[p] * .05
    if PLANT: u = .6 * sm[0][:, 0] * sm[0][:, 6] * 9 + RG.normal(0, 1, len(y)); y = (pd.Series(u).groupby(di).rank(pct=True).to_numpy() - .5) * 2; rr = y * .05
    lin = np.c_[(X, *sm)]; pred = Q.walk(dict(LIN=lin, QNT=np.c_[lin, R]), X, y, di); pred.pop("GBT")
    _, res = Q.judge(pred, y, rr, di); L, (ic, pn) = res["LIN"][0], res["QNT"]; d = (ic - L).to_numpy(); h = len(d) // 2; n = pn.to_numpy()[::10]
    return bool(Q.nw(d) > BAR and d[:h].mean() > 0 and d[h:].mean() > 0 and pn.iloc[:h].mean() > 0 and pn.iloc[h:].mean() > 0 and n.mean() / (n.std(ddof=1) / np.sqrt(len(n))) > BAR)

def qstate(X, q=8, seed=3):
    rg = np.random.default_rng(seed); bits = (np.arange(2 ** q)[:, None] >> np.arange(q)) & 1; z = 1 - 2 * bits; psi = np.full((len(X), 2 ** q), 2 ** (-q / 2), complex)
    for _ in range(2):                                                                   # ZZ feature map, two rounds
        ph = X @ z.T * .8 + .4 * sum(np.outer(X[:, i] * X[:, (i + 1) % q], z[:, i] * z[:, (i + 1) % q]) for i in range(q)); psi = psi * np.exp(-1j * ph)
        for i in range(q): p = psi.reshape(len(X), 2 ** (q - 1 - i), 2, 2 ** i); psi = (np.stack([p[:, :, 0] + p[:, :, 1], p[:, :, 0] - p[:, :, 1]], 2) / 2 ** .5).reshape(len(X), -1)
    return psi
def test_b():
    import dante_st_system as D, dante_exit_test as XT
    D.simulate = XT.VARIANTS["B no TP1, ST flip only"]; fr = []
    for tf, hrs in (("4h", 4), ("8h", 8)):
        bars, raw = D.load(tf); df = D.run(bars, raw, tf, np.random.default_rng(1), 2); close = pd.DataFrame({c: d.close for c, d in bars.items()}); L = np.log(close); k = 24 // hrs; mk = L.diff().mean(axis=1).cumsum()
        vr = pd.DataFrame({c: d.volume / d.volume.rolling(20).mean().shift(1) for c, d in bars.items()}); vol = L.diff().rolling(20 * k).std()
        g = lambda M: np.array([M.at[t, c] for t, c in zip(df.ts, df.coin)]); s = df.side.to_numpy()
        df["f0"], df["f1"] = s * g(L.diff(7 * k)), s * g(L.diff(21 * k)); df["f2"], df["f3"] = s * mk.diff(3 * k).reindex(df.ts).to_numpy(), s * mk.diff(21 * k).reindex(df.ts).to_numpy()
        df["f4"], df["f5"] = np.log(g(vr)), np.log(g(vol)); df["f6"] = np.log(df.groupby(["ts", "side"]).r.transform("size")); df["f7"] = s.astype(float); df["end"] = df.ts + pd.to_timedelta((df.bars + 2) * hrs, "h"); fr.append(df)
    a = pd.concat(fr).dropna().sort_values("ts").reset_index(drop=True); F = a[[f"f{i}" for i in range(8)]].to_numpy(); r = a.r.to_numpy()
    if NULL: r = RG.permutation(r)
    if PLANT: r = 1.2 * np.sign((F[:, 0] - np.median(F[:, 0])) * (F[:, 1] - np.median(F[:, 1]))) + RG.permutation(r)
    ks = ("QNT", "RBF", "LIN"); keep = {k: np.full(len(a), np.nan) for k in ks}; cuts = pd.date_range(a.ts.min() + pd.Timedelta(days=365), a.ts.max(), freq="60D")
    for c in cuts:
        tr, te = ((a.end < c)).to_numpy(), ((a.ts >= c) & (a.ts < c + pd.Timedelta(days=60))).to_numpy()
        if tr.sum() < 100 or not te.any(): continue
        m, sd = F[tr].mean(0), F[tr].std(0) + 1e-9; Z = np.clip((F - m) / sd, -2.5, 2.5) / 2.5; yy = np.clip(r[tr], -2, 5); mu = yy.mean(); A = qstate(Z); d2 = ((Z[:, None] - Z[tr][None]) ** 2).sum(2)
        K = dict(QNT=np.abs(A @ A[tr].conj().T) ** 2, RBF=np.exp(-d2 / np.median(d2)), LIN=Z @ Z[tr].T)
        for k in ks: G = K[k]; lam = .5 * np.trace(G[tr]) / 10; p = G @ np.linalg.solve(G[tr] + lam * np.eye(tr.sum()), yy - mu); keep[k][te] = p[te] > np.median(p[tr])
    ok = np.isfinite(keep["QNT"]); ts, r = a.ts[ok], r[ok]; h1 = (ts < ts.iloc[len(ts) // 2]).to_numpy(); av = {}
    print(f"  {ok.sum()} test trades from {ts.min().date()}; all trades avg {r.mean():+.3f}R (halves {r[h1].mean():+.3f} / {r[~h1].mean():+.3f})")
    for k in ks:
        q = keep[k][ok].astype(bool); mon = pd.PeriodIndex(ts, freq="M").astype(str).to_numpy(); g = pd.DataFrame(dict(m=mon, r=r, q=q)); dd = (g[g.q].groupby("m").r.mean() - g[~g.q].groupby("m").r.mean()).dropna(); t = dd.mean() / (dd.std() / np.sqrt(len(dd)))
        e = [r[q & h].mean() - r[~q & h].mean() for h in (h1, ~h1)]; av[k] = (r[q & h1].mean(), r[q & ~h1].mean(), t, *e)
        print(f"  {k}  keeps {q.sum()}: {r[q].mean():+.3f}R (halves {av[k][0]:+.3f} / {av[k][1]:+.3f}), drops {r[~q].mean():+.3f}R  kept-dropped t {t:+.2f}")
    v = av["QNT"]; return bool(v[2] > BAR and v[3] > 0 and v[4] > 0 and all(v[i] > max(av["RBF"][i], av["LIN"][i]) for i in (0, 1)))

def ent(w): w = w[w > 1e-12]; return -(w * np.log(w)).sum()
def rho_of(R): R = (R - R.mean(0)) / (R.std(0) + 1e-9); c = R.T @ R; return c / np.trace(c)
def daily(raw): return np.log(raw[1].resample("1D").last()).diff(), raw[0].resample("1D").first()
def test_c(raw):
    R, _ = daily(raw); R = R.iloc[:-1]; mk = R.mean(axis=1); T = len(R); S = np.full(T, np.nan); J = S.copy()
    for t in range(70, T):
        W = R.iloc[t - 59:t + 1].dropna(axis=1).to_numpy(); S[t] = ent(np.linalg.eigvalsh(rho_of(W))) / np.log(W.shape[1]); a, b = rho_of(W[30:]), rho_of(W[:30])
        J[t] = ent(np.linalg.eigvalsh((a + b) / 2)) - (ent(np.linalg.eigvalsh(a)) + ent(np.linalg.eigvalsh(b))) / 2
    lv = lambda k: np.log(np.sqrt((mk ** 2).rolling(k).mean())); y = lv(7).shift(-7).to_numpy().copy()
    if NULL: g = np.isfinite(y); y[g] = np.roll(y[g], int(RG.integers(200, 800)))
    B = np.c_[np.ones(T), lv(5), lv(20), lv(60)]; E = np.c_[B, S, S - np.r_[np.full(10, np.nan), S[:-10]], J]; ok = np.isfinite(E).all(1) & np.isfinite(y); e = {0: np.full(T, np.nan), 1: np.full(T, np.nan)}
    for s in range(365, T, 30):
        tr = ok & (np.arange(T) < s - 8); te = ok & (np.arange(T) >= s) & (np.arange(T) < s + 30)
        if te.any():
            for k, M in enumerate((B, E)): e[k][te] = y[te] - M[te] @ np.linalg.lstsq(M[tr], y[tr], rcond=None)[0]
    d = e[0] ** 2 - e[1] ** 2; d = d[np.isfinite(d)]; h = len(d) // 2; t = Q.nw(d, 10) if len(d) else np.nan; yy = y[np.isfinite(e[0])]; v = ((yy - yy.mean()) ** 2).mean()
    print(f"  out-of-sample R2: past vol {1-np.nanmean(e[0]**2)/v:+.3f}, with quantum entropy {1-np.nanmean(e[1]**2)/v:+.3f}; gain t {t:+.2f}, halves {d[:h].mean():+.4f} / {d[h:].mean():+.4f}")
    return bool(t > BAR and d[:h].mean() > 0 and d[h:].mean() > 0)

@nb.njit(cache=True)
def energy(w, S, m, lam): return w @ S @ w - lam * (w @ m)
@nb.njit(cache=True)
def sqa(S, m, w0, lam, sweeps, P, seed):
    """path-integral annealing: P copies coupled through a fading transverse field; moves swap a held coin with any other coin."""
    np.random.seed(seed); n = len(m); W = np.empty((P, n)); best = w0.copy(); be = energy(w0, S, m, lam)
    for p in range(P): W[p] = w0
    for s in range(sweeps):
        f = 1 - s / sweeps; gam = 2.0 * f + 1e-3; Tm = .05 * f + 1e-3; Jt = -.5 * P * Tm * np.log(np.tanh(gam / (P * Tm))) if P > 1 else 0.0
        for p in range(P):
            for _ in range(n):
                i, j = np.random.randint(n), np.random.randint(n)
                if W[p, i] == W[p, j]: continue
                v = W[p].copy(); v[i], v[j] = v[j], v[i]; dE = (energy(v, S, m, lam) - energy(W[p], S, m, lam)) / P; c = 0.0
                if P > 1:
                    for q in ((p - 1) % P, (p + 1) % P): c -= Jt * ((v[i] - W[p, i]) * W[q, i] + (v[j] - W[p, j]) * W[q, j]) * .02
                if dE + c <= 0 or np.random.random() < np.exp(-(dE + c) / Tm):
                    W[p] = v; e = energy(v, S, m, lam)
                    if e < be: be = e; best = v.copy()
    return best
def test_d(raw):
    R, O = daily(raw); L = R.cumsum().where(R.notna()); out, tsl = [], []
    for t in range(90, len(R) - 9, 7):
        W = R.iloc[t - 59:t + 1]; fw = (O.iloc[t + 8] / O.iloc[t + 1] - 1); mom = L.iloc[t] - L.iloc[t - 21]; g = (W.notna().all() & fw.notna() & mom.notna()).to_numpy()
        if g.sum() < 20: continue
        A = W.to_numpy()[:, g]; C = np.cov(A.T); C = .7 * C + .3 * np.diag(np.diag(C)); S = C / np.mean(np.diag(C)) / 12; f = fw.to_numpy()[g]; x = mom.to_numpy()[g]
        if NULL: f = RG.permutation(f)
        m = (pd.Series(x).rank(pct=True).to_numpy() - .5) * 2 / 12; o = np.argsort(x); w = np.zeros(len(x)); w[o[-6:]] = 1; w[o[:6]] = -1
        out.append([(u / 6 * f).sum() - 4 * Q.FEE for u in (w, sqa(S, m, w, 1.5, 120, 8, 1), sqa(S, m, w, 1.5, 120, 1, 1))]); tsl.append(R.index[t])
    a = np.array(out); h = len(a) // 2; z = a / a.std(0); sh = a.mean(0) / a.std(0) * np.sqrt(52)
    for k, n in enumerate(("plain top/bottom 6", "quantum annealing", "ordinary search")): print(f"  {n:<19} {a[:,k].mean()*100:+.2f}% a week, Sharpe {sh[k]:+.2f} (halves {a[:h,k].mean()/a[:h,k].std()*52**.5:+.2f} / {a[h:,k].mean()/a[h:,k].std()*52**.5:+.2f})")
    d = z[:, 1] - z[:, 0]; t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))); q = z[:, 1] - z[:, 2]; print(f"  quantum vs plain t {t:+.2f}; quantum vs ordinary search t {q.mean()/(q.std(ddof=1)/np.sqrt(len(q))+1e-12):+.2f}; {len(a)} weeks")
    return bool(t > BAR and d[:h].mean() > 0 and d[h:].mean() > 0)
if __name__ == "__main__":
    raw = Q.load(); res = {}
    for n, f in (("A MEMORY", lambda: test_a(raw)), ("B FILTER", test_b), *(() if PLANT else (("C ENTROPY", lambda: test_c(raw)), ("D ANNEAL", lambda: test_d(raw))))):
        print(f"\n== {n}{'  (SCRAMBLED TARGETS)' if NULL else ''} ==", flush=True); res[n] = f(); print("  ->", "PASS" if res[n] else "REJECT", flush=True)
    print("\nVERDICT:", ", ".join(k for k, v in res.items() if v) or "none pass")
