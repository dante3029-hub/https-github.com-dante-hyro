#!/usr/bin/env python3
"""
side_hunt.py -- PRE-REGISTERED battery of standalone strategies to run ALONGSIDE the Dante Book (14 Dec 2026).
Committed to git BEFORE it was first run: the commit is the pre-registration. No parameter was tuned.

WHY THESE SIX. The book is almost all trend-following (trend leg, momentum, Dante 4h) plus carry. In 2025-26 its
long side earned little because alt rallies kept failing. A useful new leg has to earn from something else:
coin-specific strength with the market removed, a structural premium, an event the book never trades (the book
can't trade a coin in its first ~55 days), crowding, or mean reversion in chop. One fixed parameter set each.

DATA   taker_data 1h -> UTC daily candles (63 coins, Feb 2023 - Sep 2026); funding_data (24 coins, 8h rates).
       Returns close-to-close, clipped to [-90%, +300%]. Decisions at the daily close, held from the next day.
       Fees 0.085% per side on every change in weight. Funding cash flows charged where funding data exists
       (24 coins), zero elsewhere (stated as a limitation).
MARKET M = equal-weight daily return of all coins trading that day (>= 10 coins).
BETA   rolling 60-day beta of each coin to M (min 40 days), known at the close.

S1 RESIDUAL MOMENTUM (beta-neutral). Residual return e = r - beta(t-1) * M; score = sum of e over 21 days.
   Long top 6, short bottom 6 (>= 12 coins); each day's picks held 7 days (7 staggered slices, 0.5/6 per name);
   the combined position is beta-hedged daily with the equal-weight market basket.
S2 BETTING AGAINST BETA (beta-neutral). Shrunk beta bs = 0.6*beta + 0.4 (floor 0.2). Long the 6 lowest-bs coins,
   scaled by 1/mean(bs) of the 6; short the 6 highest, scaled the same way (each side beta 1); 7-day slices,
   0.5 per slice; beta-hedged daily.
S3 NEW-LISTING SHORT. Coins whose data starts after 2023-03-01 (listed during the sample): short 0.1 of equity
   from day 3 to day 62 after the first data day. Control: the same window shorted on 20 random established
   coins (>= 120 days of history, or already trading when the data starts: FIX before any result, the first
   run crashed because early listings had no coin with 120 days of data). Scored on the EXCESS over the control (new listings vs established coins).
S4 FUNDING CROWDING (market timing). F = median over coins of the 3-day average daily funding; z = (F - 180-day
   mean) / 180-day std (min 90 days). z > +1.5 -> short the equal-weight basket of the funding coins; z < -1.5 ->
   long; each day's signal held 7 days (staggered). Control: 200 circular shifts of the signal (>= 30 days).
S5 CHOP MEAN REVERSION. Per coin: 20-day efficiency ratio < 0.25 and close more than 2 std from the 20-day mean
   -> fade it (short above, long below); exit at the close where it crosses the mean, or after 5 days; size = 1%
   daily volatility per position (cap 0.3). Control: each trade's 10 random-day twins (same coin, side, length).
S6 IDIOSYNCRATIC TREND (beta-neutral). Residual index I = cumulative e; position = sign(SMA10(I) - SMA40(I)) /
   20-day residual volatility, scaled to gross 1 daily, beta-hedged daily.

BOOK (to judge "works alongside"): trend leg (mom_agree.trendbook: 10/40 + ST+structure + Turtle), momentum (21-day
   rank, mom_agree), carry (7-day average funding rank, long 5 lowest / short 5 highest, 7 slices, funding cash
   flows), Dante 4h (new exit, 0.5% risk per trade, marked to market on 4h bars). Each leg scaled to unit
   volatility over the common window, equal weight.
BAR (6 candidates):
   PASS = monthly-clustered t > 2.5 (S1, S2, S6 on net P&L; S3 on excess over control; S4 on net P&L AND circular-
          shift p < 0.05; S5 on trade excess over twins), Sharpe > 0 in both halves (split 2025-01-05),
          AND adding it to the book (as a 5th equal-risk leg) raises the book's Sharpe in BOTH halves.
   Anything that passes goes to Binance 2019-23 (never seen) before it is used.
USAGE  python3 side_hunt.py     (needs /tmp/rb on the path for the Dante modules; writes side_hunt_pnl.csv)
"""
import contextlib
import io
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, "/tmp/rb")
FEE = 0.00085
SPLIT = pd.Timestamp("2025-01-05")
BAR_T = 2.5
rg = np.random.default_rng(1412)


# ------------------------------------------------------------------ helpers
def sh(x):
    x = pd.Series(x).dropna()
    return x.mean() / x.std() * math.sqrt(365) if len(x) > 20 and x.std() > 0 else float("nan")


def tmon(x):
    m = pd.Series(x).resample("ME").sum()
    return m.mean() / m.std(ddof=1) * math.sqrt(len(m)) if len(m) > 2 and m.std() > 0 else float("nan")


def dd15(x):
    x = pd.Series(x).dropna()
    s = x * (0.15 / (x.std() * math.sqrt(365))) if x.std() > 0 else x
    eq = (1 + s).cumprod()
    return (eq / eq.cummax() - 1).min()


def halves(x):
    x = pd.Series(x)
    return sh(x[x.index < SPLIT]), sh(x[x.index >= SPLIT])


def from_active(p, w):
    """series from the first day the strategy holds a position."""
    act = w.abs().sum(axis=1)
    first = act[act > 0].index.min()
    return p[p.index > first]


def top_bottom(score, k=6, minn=12):
    rk = score.rank(axis=1, ascending=False, method="first")
    n = score.notna().sum(axis=1)
    ok = (n >= minn).values[:, None]
    top = rk.le(k) & ok
    bot = rk.gt(n.values[:, None] - k) & score.notna() & ok
    return top, bot


def slices(daily, hold=7):
    return daily.fillna(0.0).rolling(hold, min_periods=1).sum() / hold


def pnl(w, R, Fd=None):
    w = w.fillna(0.0)
    wl = w.shift(1).fillna(0.0)
    g = (wl * R.reindex_like(w).fillna(0.0)).sum(axis=1)
    fee = w.diff().abs().sum(axis=1).fillna(0.0) * FEE
    fee.iloc[0] = w.iloc[0].abs().sum() * FEE
    fc = (wl * Fd.reindex_like(w).fillna(0.0)).sum(axis=1) if Fd is not None else 0.0
    return g - fee - fc


def hedge(w, beta, avail):
    b = beta.reindex_like(w).fillna(1.0)
    B = (w * b).sum(axis=1)
    a = avail.reindex_like(w).fillna(False).astype(float)
    n = a.sum(axis=1).replace(0, np.nan)
    return w + a.mul((-B / n).fillna(0.0), axis=0)


# ------------------------------------------------------------------ data
def load_daily():
    C, H, L = {}, {}, {}
    for f in sorted(os.listdir("taker_data")):
        if not f.endswith("_1h.csv"):
            continue
        d = pd.read_csv("taker_data/" + f, usecols=["open_time", "open", "high", "low", "close", "volume"])
        d.index = pd.to_datetime(d.open_time, unit="ms")
        d = d[~d.index.duplicated()].sort_index()
        g = d.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        g = g[(g.high > g.low) & (g > 0).all(axis=1)]
        k = f[:-7]
        C[k], H[k], L[k] = g.close, g.high, g.low
    idx = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in C.values()])))
    C = pd.DataFrame(C).reindex(idx); H = pd.DataFrame(H).reindex(idx); L = pd.DataFrame(L).reindex(idx)
    return C, H, L


def load_funding(idx):
    F = {}
    for f in sorted(os.listdir("funding_data")):
        if not f.endswith("_funding.csv"):
            continue
        d = pd.read_csv("funding_data/" + f)
        s = pd.Series(d.rate.astype(float).values, index=pd.to_datetime(d.ts, unit="ms"))
        s = s[~s.index.duplicated()].sort_index()
        F[f.replace("_funding.csv", "")] = s.resample("1D").sum(min_count=1)
    return pd.DataFrame(F).reindex(idx)


def roll_beta(R, M, n=60, mp=40):
    Mb = pd.DataFrame(np.repeat(M.values[:, None], R.shape[1], 1), index=R.index, columns=R.columns).where(R.notna())
    mr, mm = R.rolling(n, mp).mean(), Mb.rolling(n, mp).mean()
    cov = (R * Mb).rolling(n, mp).mean() - mr * mm
    var = (Mb * Mb).rolling(n, mp).mean() - mm * mm
    return cov / var.replace(0, np.nan), Mb


# ------------------------------------------------------------------ book legs
def dante_daily(idx):
    import dante_st_system as D
    import dante_exit_test as X
    D.simulate = X.VARIANTS["B no TP1, ST flip only"]
    bars, raw = D.load("4h")
    tr = D.run(bars, raw, "4h", np.random.default_rng(7), n_ctrl=1)
    out = []
    for coin, d in bars.items():
        t = tr[tr.coin == coin]
        if t.empty:
            continue
        R4 = d.close.pct_change().fillna(0.0).to_numpy()
        pos = np.zeros(len(d)); fee = np.zeros(len(d))
        loc = {ts: k for k, ts in enumerate(d.index)}
        for row in t.itertuples():
            i = loc.get(row.ts)
            if i is None:
                continue
            busy = i + int(row.bars)
            j1, j2 = i + 1, max(i + 1, busy - 1)
            if j1 >= len(d):
                continue
            w = row.side * 0.005 / row.pct
            j2 = min(j2, len(d) - 1)
            pos[j1:j2 + 1] += w
            # FIX (sanity check failed on first run): mark to market misses the stop bar's loss and the exit gap.
            # Book the difference on the exit bar so every trade adds up to exactly its backtest result (0.5% x R).
            mtm = (w * R4[j1:j2 + 1]).sum()
            fee[min(busy, len(d) - 1)] -= 0.005 * row.r - mtm
        out.append(pd.Series(pos * R4 - fee, index=d.index))
    p = pd.concat(out, axis=1).sum(axis=1).resample("1D").sum()
    chk = (tr.r * 0.005).sum()
    return p.reindex(idx), chk, len(tr)


def main():
    C, H, L = load_daily()
    idx = C.index
    R = C.pct_change(fill_method=None).clip(-0.9, 3.0)
    avail = C.notna()
    cnt = R.notna().sum(axis=1)
    M = R.mean(axis=1).where(cnt >= 10)
    Fd = load_funding(idx)
    fcoins = [c for c in Fd.columns if c in C.columns]
    Fd = Fd[fcoins]
    beta, Mb = roll_beta(R, M)
    E = R - beta.shift(1) * Mb
    print(f"{C.shape[1]} coins, {idx[0].date()} -> {idx[-1].date()}; funding coins {len(fcoins)}", flush=True)

    res, W = {}, {}

    # S1 residual momentum
    score = E.rolling(21, min_periods=15).sum()
    top, bot = top_bottom(score)
    w1 = hedge(slices(top.astype(float) - bot.astype(float)) * (0.5 / 6), beta, avail)
    res["S1 residual momentum"] = from_active(pnl(w1, R, Fd), w1); W["S1 residual momentum"] = w1

    # S2 betting against beta
    bs = (0.6 * beta + 0.4).clip(lower=0.2)
    low, high = top_bottom(-bs)
    mL = (bs * low).sum(axis=1) / 6; mH = (bs * high).sum(axis=1) / 6
    daily2 = low.astype(float).div(6 * mL, axis=0).fillna(0) - high.astype(float).div(6 * mH, axis=0).fillna(0)
    w2 = hedge(slices(daily2) * 0.5, beta, avail)
    res["S2 betting against beta"] = from_active(pnl(w2, R, Fd), w2); W["S2 betting against beta"] = w2

    # S3 new-listing short
    first = C.apply(lambda s: s.first_valid_index())
    new = first[first > pd.Timestamp("2023-03-01")].sort_values()
    w3 = pd.DataFrame(0.0, index=idx, columns=C.columns); wc = w3.copy(); ev = []
    for coin, f0 in new.items():
        a, b = f0 + pd.Timedelta(days=3), f0 + pd.Timedelta(days=62)
        if a > idx[-1]:
            continue
        w3.loc[a:b, coin] -= 0.1
        # established = already trading when the data starts (listed before the sample) or >= 120 days of history
        elig = [c for c in C.columns if (first[c] <= pd.Timestamp("2023-03-01") or first[c] <= a - pd.Timedelta(days=120))
                and c != coin and a in idx and pd.notna(C.at[a, c])]
        pick = rg.choice(elig, size=min(20, len(elig)), replace=False)
        wc.loc[a:b, list(pick)] -= 0.1 / len(pick)
        bb = min(b, idx[-1])
        r_new = -(C.at[bb, coin] / C.at[a, coin] - 1) if pd.notna(C.at[a, coin]) and pd.notna(C.at[bb, coin]) else np.nan
        r_ctl = np.nanmean([-(C.at[bb, c] / C.at[a, c] - 1) for c in pick])
        ev.append((coin, f0.date(), r_new, r_ctl))
    p3, pc3 = pnl(w3, R, Fd), pnl(wc, R, Fd)
    x3 = from_active(p3 - pc3, w3)
    res["S3 new-listing short"] = from_active(p3, w3); W["S3 new-listing short"] = w3

    # S4 funding crowding
    F = Fd.rolling(3, min_periods=2).mean().median(axis=1)
    z = (F - F.rolling(180, min_periods=90).mean()) / F.rolling(180, min_periods=90).std()
    sig = pd.Series(np.where(z > 1.5, -1.0, np.where(z < -1.5, 1.0, 0.0)), index=idx).where(z.notna(), 0.0)
    af = avail[fcoins]
    bw = af.astype(float).div(af.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    def p4_of(sg):
        return pnl(bw.mul(sg.rolling(7, min_periods=1).sum() / 7, axis=0), R[fcoins], Fd)
    zstart = z.first_valid_index()
    p4 = p4_of(sig)[lambda s: s.index > zstart]
    res["S4 funding crowding"] = p4; W["S4 funding crowding"] = bw.mul(sig.rolling(7, min_periods=1).sum() / 7, axis=0)
    act = sig[sig.index > zstart].to_numpy(); shp = []
    for _ in range(200):
        s = int(rg.integers(30, len(act) - 30))
        sg = sig.copy(); sg[sg.index > zstart] = np.roll(act, s)
        shp.append(sh(p4_of(sg)[lambda q: q.index > zstart]))
    p4_pval = float(np.mean(np.array(shp) >= sh(p4)))
    n_sig = int((act != 0).sum())

    # S5 chop mean reversion
    sma = C.rolling(20, min_periods=20).mean(); sd = C.rolling(20, min_periods=20).std()
    Z = (C - sma) / sd
    ER = (C - C.shift(20)).abs() / C.diff().abs().rolling(20, min_periods=20).sum()
    VOL = R.rolling(20, min_periods=15).std()
    w5 = pd.DataFrame(0.0, index=idx, columns=C.columns); trades = []
    for k, coin in enumerate(C.columns):
        c, zz, er, vv = C[coin].to_numpy(), Z[coin].to_numpy(), ER[coin].to_numpy(), VOL[coin].to_numpy()
        n = len(c); t = 0
        while t < n - 1:
            if np.isfinite(zz[t]) and np.isfinite(er[t]) and np.isfinite(vv[t]) and vv[t] > 0 and er[t] < 0.25 and abs(zz[t]) > 2:
                side = -np.sign(zz[t]); size = min(0.01 / vv[t], 0.3); x = None
                for j in range(t + 1, min(t + 6, n)):
                    if not np.isfinite(zz[j]):
                        x = j; break
                    if (side > 0 and zz[j] >= 0) or (side < 0 and zz[j] <= 0) or j == t + 5:
                        x = j; break
                if x is None:
                    x = n - 1
                if np.isfinite(c[t]) and np.isfinite(c[x]):
                    w5.iloc[t:x, k] = side * size
                    ret = side * (c[x] / c[t] - 1) - 2 * FEE
                    Lh = x - t; ok = np.flatnonzero(np.isfinite(c[:n - Lh]) & np.isfinite(c[Lh:]))
                    tw = [side * (c[s + Lh] / c[s] - 1) - 2 * FEE for s in rg.choice(ok, size=min(10, len(ok)), replace=False)] if len(ok) else []
                    trades.append((idx[t], coin, side, ret, ret - (np.mean(tw) if tw else 0.0), Lh))
                t = x
                continue
            t += 1
    T5 = pd.DataFrame(trades, columns=["t", "coin", "side", "ret", "ex", "days"]).set_index("t").sort_index()
    res["S5 chop mean reversion"] = from_active(pnl(w5, R, Fd), w5); W["S5 chop mean reversion"] = w5

    # S6 idiosyncratic trend
    I = E.fillna(0.0).cumsum().where(R.notna())
    s6 = np.sign(I.rolling(10, min_periods=10).mean() - I.rolling(40, min_periods=40).mean())
    rv = E.rolling(20, min_periods=15).std()
    raw6 = (s6 / rv).replace([np.inf, -np.inf], np.nan)
    w6 = hedge(raw6.div(raw6.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0), beta, avail)
    res["S6 idiosyncratic trend"] = from_active(pnl(w6, R, Fd), w6); W["S6 idiosyncratic trend"] = w6

    # ---------------- book legs
    print("building book legs (trend, momentum, carry, Dante 4h) ...", flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        import mom_agree as MA
    trend = MA.trendbook().reindex(idx); mom = MA.book(MA.picks()).reindex(idx)
    Fd7 = Fd.rolling(7, min_periods=5).mean().where(avail[fcoins])
    ct, cb = top_bottom(-Fd7, k=5, minn=10)
    wcar = slices(ct.astype(float) - cb.astype(float)) * (0.5 / 5)
    carry = from_active(pnl(wcar, R[fcoins], Fd), wcar).reindex(idx)
    dante, chk, ntr = dante_daily(idx)
    print(f"  Dante 4h: {ntr} trades; marked-to-market total {dante.sum()*100:+.1f}% vs trade-R total {chk*100:+.1f}% (0.5% risk)")
    legs = pd.DataFrame({"trend": trend, "momentum": mom, "carry": carry, "dante": dante})
    legs = legs[legs.notna().all(axis=1)]
    legs = legs.loc[legs.index >= max(legs.apply(lambda s: s.ne(0).idxmax()))]
    Z_ = legs / legs.std()
    book = Z_.mean(axis=1)
    b1, b2 = halves(book)
    print(f"  book window {legs.index[0].date()} -> {legs.index[-1].date()}: Sharpe {sh(book):.2f} (halves {b1:.2f} / {b2:.2f})")
    print("  leg Sharpes: " + ", ".join(f"{c} {sh(legs[c]):.2f} ({halves(legs[c])[0]:.2f} / {halves(legs[c])[1]:.2f})" for c in legs))

    # ---------------- results
    print(f"\n{'candidate':<26}{'from':>11}{'Sharpe':>7}{'H1':>6}{'H2':>6}{'bar t':>7}{'DD@15%':>8}"
          f"{'c.trend':>8}{'c.mom':>6}{'c.carry':>8}{'c.dante':>8}{'c.book':>7}{'book+it H1 / H2':>17}  verdict")
    out = {}
    for name, p in res.items():
        p = p.dropna()
        if name.startswith("S3"):
            bt = tmon(x3); extra = f"excess t {bt:+.2f}"
        elif name.startswith("S5"):
            m = T5.ex.groupby(T5.index.to_period("M")).mean(); bt = m.mean() / m.std(ddof=1) * math.sqrt(len(m))
        else:
            bt = tmon(p)
        h1, h2 = halves(p)
        al = p.reindex(Z_.index).fillna(0.0)
        bp = pd.concat([Z_, (al / al.std()).rename("cand")], axis=1).mean(axis=1)
        bp1, bp2 = halves(bp)
        cors = [al.corr(Z_[c]) for c in ["trend", "momentum", "carry", "dante"]] + [al.corr(book)]
        ok = bt > BAR_T and h1 > 0 and h2 > 0 and bp1 > b1 and bp2 > b2
        if name.startswith("S4"):
            ok = ok and p4_pval < 0.05
        out[name] = p
        print(f"{name:<26}{str(p.index[0].date()):>11}{sh(p):7.2f}{h1:6.2f}{h2:6.2f}{bt:+7.2f}{dd15(p)*100:7.1f}%"
              + "".join(f"{c:8.2f}" if i != 1 else f"{c:6.2f}" for i, c in enumerate(cors[:4])) + f"{cors[4]:7.2f}"
              + f"   {bp1:.2f} / {bp2:.2f}  {'PASS' if ok else 'reject'}", flush=True)
    print(f"{'(book without)':<26}{'':>11}{sh(book):7.2f}{b1:6.2f}{b2:6.2f}")

    # ---------------- details
    print(f"\nS3 new listings: {len(ev)} events; short return over the 60 days vs 20 random established coins:")
    evd = pd.DataFrame(ev, columns=["coin", "listed", "short_new", "short_ctrl"])
    evd["excess"] = evd.short_new - evd.short_ctrl
    print("   " + "  ".join(f"{r.coin} {r.excess*100:+.0f}%" for r in evd.itertuples()))
    print(f"   new beat control in {int((evd.excess > 0).sum())}/{len(evd)}; median excess {evd.excess.median()*100:+.1f}%; "
          f"standalone (not vs control) Sharpe {sh(res['S3 new-listing short']):.2f}, excess-series Sharpe {sh(x3):.2f}, halves {halves(x3)[0]:.2f} / {halves(x3)[1]:.2f}")
    fl = []
    for coin in ["SUI", "1000PEPE", "WLD", "1000RATS"]:
        if coin in Fd.columns and coin in first.index:
            a = first[coin] + pd.Timedelta(days=3)
            fl.append((coin, Fd[coin].loc[a:a + pd.Timedelta(days=59)].mean() * 365 * 100))
    print("   funding in the first 60 days (annualised, + = shorts get paid): " + ", ".join(f"{c} {v:+.0f}%/yr" for c, v in fl))
    print(f"S4 funding crowding: {n_sig} signal days; circular-shift p = {p4_pval:.3f}")
    print(f"S5 chop MR: {len(T5)} trades, win {(T5.ret>0).mean()*100:.0f}%, avg {T5.ret.mean()*100:+.2f}%, "
          f"vs twins {T5.ex.mean()*100:+.2f}%, longs {T5[T5.side>0].ret.mean()*100:+.2f}% shorts {T5[T5.side<0].ret.mean()*100:+.2f}%")
    # ---------------- NOT pre-registered, information only: how S1 sits next to the momentum leg
    s1 = res["S1 residual momentum"].reindex(Z_.index).fillna(0.0); s1z = s1 / s1.std()
    rep = pd.concat([Z_.drop(columns="momentum"), s1z.rename("s1")], axis=1).mean(axis=1)
    spl = pd.concat([Z_.drop(columns="momentum"), ((Z_["momentum"] + s1z) / 2).rename("mom_split")], axis=1)
    spl = spl / spl.std(); spl = spl.mean(axis=1)
    print("\nINFO (not pre-registered): S1 next to the momentum leg")
    for nm, x in [("book as is", book), ("S1 REPLACES momentum", rep), ("momentum budget split 50/50 with S1", spl)]:
        print(f"   {nm:<38} Sharpe {sh(x):.2f}  halves {halves(x)[0]:.2f} / {halves(x)[1]:.2f}")
    print(f"   S1 vs market: corr {s1.corr(M.reindex(s1.index)):.2f}; S1 vs momentum by half: "
          f"{s1[s1.index<SPLIT].corr(Z_.momentum[Z_.index<SPLIT]):.2f} / {s1[s1.index>=SPLIT].corr(Z_.momentum[Z_.index>=SPLIT]):.2f}")
    pd.DataFrame({**out, "book": book}).to_csv("side_hunt_pnl.csv")


if __name__ == "__main__":
    main()
