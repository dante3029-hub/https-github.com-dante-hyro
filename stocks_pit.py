#!/usr/bin/env python3
"""stocks_pit.py -- the three stock 'Maybes' on a SURVIVORSHIP-FREE universe (6 Dec 2026). Fixed before running.
  universe   point-in-time S&P 500 since 2010: today's members (Wikipedia 'List of S&P 500 companies') walked back
             through the 'Selected changes' table (date, added, removed). A stock counts only on days it was a member.
             Prices: Yahoo (auto-adjusted); long-delisted names are often missing -> coverage is reported.
  1 MOMENTUM 12-1   month-end: rank members with data by return from t-252 to t-21; hold the top 10 equal weight for
             the month; 0.10%/side on turnover. Control: 10 random members, 40 seeds.
             PASS: excess > 0 in both halves and monthly t > 2.
  2 EMA 20/50 + 5% STOP   ema_stocks.py rules (cross up -> buy next open; exit open after the cross down; 5% stop),
             only signals on member days. Control: random member day, same stock, same hold, same stop.
             PASS: excess > 0 in both halves and monthly t > 2.
  3 BNF + 200-DAY BRAKE   bnf_brake.py variant B (10% below SMA25, 10% per position, max 10, max 3 when SPY < its
             200-day), only signals on member days. Also variant A (each position hedged with short SPY).
             PASS: the HEDGED version's Sharpe > 0.3 in both halves (an edge beyond the market).
  each strategy runs twice: point-in-time members vs today's survivors only (the gap = survivorship flattery)
  halves split at 2018-01-01.  python3 stocks_pit.py (server; needs bnf_stocks.py, ema_stocks.py, bnf_brake.py,
  internet; pip install lxml if pandas.read_html asks)."""
import sys, io, math, zlib, urllib.request, numpy as np, pandas as pd
START, SPLIT = "2010-01-01", pd.Timestamp("2018-01-01")
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
def yahoo(t): return t.replace(".", "-")
def membership():
    req = urllib.request.Request(WIKI, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    tabs = pd.read_html(io.StringIO(html))
    flat = lambda df: ["_".join(str(x) for x in c).strip() if isinstance(c, tuple) else str(c) for c in df.columns]
    cur_t = next((t for t in tabs if any(str(c).lower() == "symbol" for c in flat(t))), None)
    ch = next((t for t in tabs if any("added" in c.lower() for c in flat(t)) and any("removed" in c.lower() for c in flat(t))), None)
    if cur_t is None or ch is None:
        sys.exit("  Wikipedia layout changed: could not find the constituents and changes tables. Tables seen: "
                 + " | ".join(", ".join(flat(t))[:120] for t in tabs[:4]))
    cur_t = cur_t.copy(); cur_t.columns = flat(cur_t)
    cur = set(cur_t[[c for c in cur_t.columns if c.lower() == "symbol"][0]].astype(str).str.strip())
    ch = ch.copy(); ch.columns = flat(ch)
    pick = lambda f, what: next((c for c in ch.columns if f(c.lower())), None) or sys.exit(f"  no {what} column in: {list(ch.columns)}")
    dcol = pick(lambda c: "date" in c, "date")
    acol = pick(lambda c: "added" in c and ("ticker" in c or "symbol" in c), "added-ticker")
    rcol = pick(lambda c: "removed" in c and ("ticker" in c or "symbol" in c), "removed-ticker")
    print(f"  Wikipedia tables: {len(cur)} current members; changes columns used: {dcol} | {acol} | {rcol}")
    ch["d"] = pd.to_datetime(ch[dcol], errors="coerce"); ch = ch.dropna(subset=["d"]).sort_values("d", ascending=False)
    events, mem = [], set(cur)
    for _, r in ch.iterrows():                         # walk backwards: undo each change
        a, rm = str(r[acol]).strip(), str(r[rcol]).strip()
        events.append((r["d"], set(mem)))              # membership valid FROM this date on
        if a and a != "nan": mem.discard(a)
        if rm and rm != "nan": mem.add(rm)
        if r["d"] < pd.Timestamp(START): break
    events.append((pd.Timestamp("1990-01-01"), set(mem)))
    events.sort(key=lambda x: x[0])
    return cur, events
def mask_for(events, days, tickers):
    M = pd.DataFrame(False, index=days, columns=tickers); ev = events + [(pd.Timestamp("2100-01-01"), None)]
    for (d0, mem), (d1, _) in zip(ev, ev[1:]):
        rows = (days >= d0) & (days < d1)
        cols = [t for t in tickers if t in mem]
        if rows.any() and cols: M.loc[rows, cols] = True
    return M
def stats(r, per=252):
    r = r.dropna(); eq = (1 + r).cumprod()
    return r.mean() / r.std() * math.sqrt(per) if r.std() > 0 else 0.0, (eq / eq.cummax() - 1).min()
def tstat(exc_m):
    exc_m = exc_m[exc_m != 0]; return exc_m.mean() / (exc_m.std(ddof=1) / math.sqrt(len(exc_m))), int((exc_m > 0).sum()), len(exc_m)
def momentum(px, M, rg):
    rets = px.pct_change().fillna(0.0); score = px.shift(21) / px.shift(252) - 1
    me = set(pd.Series(px.index, index=px.index).groupby([px.index.year, px.index.month]).max())
    def run(pick):
        w = pd.Series(0.0, index=px.columns); out = []
        for i, day in enumerate(px.index):
            r = (w * rets.iloc[i]).sum() if i else 0.0
            if day in me:
                elig = score.iloc[i][M.iloc[i] & px.iloc[i].notna()].dropna()
                nw = pd.Series(0.0, index=px.columns)
                if len(elig) >= 30: nw[pick(elig)] = 0.1
                r -= (nw - w).abs().sum() * 0.0010; w = nw
            out.append(r)
        return pd.Series(out, index=px.index)
    real = run(lambda s: s.nlargest(10).index)
    ctrl = pd.concat([run(lambda s, g=np.random.default_rng(zlib.crc32(f"pm{k}".encode())): g.choice(s.index, 10, replace=False))
                      for k in range(40)], axis=1).mean(axis=1)
    return real.iloc[260:], ctrl.iloc[260:]
def ema_test(data, M, rg):
    import ema_stocks as ES
    rows = []
    for tk, d in data.items():
        if tk not in M.columns: continue
        mem = M[tk].reindex(d.index).fillna(False).to_numpy(); n = len(d)
        member_days = np.flatnonzero(mem[:n - 2])
        for eb, xb in ES.signals(d):
            if eb < 1 or not mem[eb - 1]: continue
            r, hold = ES.hold_trade(d, eb, xb, ES.STOP)
            cand = member_days[(member_days > 60) & (member_days < n - (xb - eb) - 1)]
            if len(cand) == 0: continue
            ctl = [ES.hold_trade(d, s, s + (xb - eb), ES.STOP)[0] for s in rg.choice(cand, 20)]
            rows.append((d.index[eb], r, np.mean(ctl)))
    df = pd.DataFrame(rows, columns=["ts", "r", "ctrl"]).sort_values("ts"); df["x"] = df.r - df.ctrl
    return df
def bnf_test(data, M, spy):
    import bnf_stocks as BS, bnf_brake as BB
    orig = BS.trades
    def filtered(d, thresh):
        tk = d.attrs.get("tk"); mem = M[tk].reindex(d.index).fillna(False).to_numpy() if tk in M.columns else np.zeros(len(d), bool)
        return [(eb, ex, r) for eb, ex, r in orig(d, thresh) if eb >= 1 and mem[eb - 1]]
    BS.trades = filtered
    try:
        out = {v: BB.book(data, spy, v) for v in ("B", "A")}
    finally:
        BS.trades = orig
    return out
def main():
    import ema_stocks as ES
    cur, events = membership()
    ever = sorted(set().union(*[m for _, m in events]) | cur)
    print(f"\n  S&P 500 point-in-time: {len(cur)} members today, {len(ever)} ever since {START}; downloading prices...", flush=True)
    data = {}
    for t in ever:
        d = ES.load([yahoo(t)]).get(yahoo(t))
        if d is not None:
            d = d[d.index >= START]; d.attrs["tk"] = t; data[t] = d
    spy = ES.load(["SPY"])["SPY"]; spy = spy[spy.index >= START]
    days = spy.index; M = mask_for(events, days, ever)
    have = [t for t in ever if t in data]; mday = M.values.sum(); cov = M[have].values.sum() / mday
    print(f"  prices found for {len(have)}/{len(ever)} tickers; coverage of member-days: {cov*100:.1f}%"
          f"  (missing = mostly long-delisted names; their losses are not in the test)\n")
    Ms = pd.DataFrame(False, index=days, columns=ever); Ms.loc[:, [t for t in ever if t in cur]] = True   # today's members, all history (the old biased way)
    px = pd.DataFrame({t: data[t].close for t in have}).reindex(days)
    rg = np.random.default_rng(zlib.crc32(b"pit"))
    for lab, MM in (("point-in-time", M[have]), ("survivors only", Ms[have])):
        print(f"  ===== universe: {lab} =====")
        real, ctrl = momentum(px, MM, rg); exc = real - ctrl
        t, up, nm = tstat(exc.resample("ME").sum()); h1, h2 = exc[exc.index < SPLIT].mean() * 25200, exc[exc.index >= SPLIT].mean() * 25200
        sh, dd = stats(real); ok = t > 2 and h1 > 0 and h2 > 0
        print(f"  1 momentum 12-1 top 10   Sharpe {sh:4.2f}  DD {dd*100:5.1f}%  excess {exc.mean()*25200:+5.1f}%/yr  halves {h1:+.1f}% / {h2:+.1f}%"
              f"  t {t:+.2f} ({up}/{nm})  {'PASS' if ok else 'REJECT'}")
        df = ema_test(data, MM, rg); t, up, nm = tstat(df.groupby(df.ts.dt.to_period("M")).x.mean())
        h1, h2 = df.x[df.ts < SPLIT].mean(), df.x[df.ts >= SPLIT].mean(); ok = t > 2 and h1 > 0 and h2 > 0
        print(f"  2 EMA 20/50 + 5% stop    {len(df)} trades  avg {df.r.mean()*100:+.2f}%  random {df.ctrl.mean()*100:+.2f}%  halves {h1*100:+.2f}% / {h2*100:+.2f}%"
              f"  t {t:+.2f} ({up}/{nm})  {'PASS' if ok else 'REJECT'}")
        bk = bnf_test(data, MM, spy)
        b = bk["B"]; a = bk["A"]; shb, ddb = stats(b); sha1, _ = stats(a[a.index < SPLIT]); sha2, _ = stats(a[a.index >= SPLIT])
        ok = sha1 > 0.3 and sha2 > 0.3
        print(f"  3 BNF + 200-day brake    account Sharpe {shb:4.2f}  DD {ddb*100:5.1f}%  corr SPY {b.corr(spy.close.pct_change().reindex(b.index)):.2f}"
              f"  | hedged with SPY: Sharpe halves {sha1:+.2f} / {sha2:+.2f}  {'PASS' if ok else 'REJECT'}\n")
if __name__ == "__main__":
    main()
