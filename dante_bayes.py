"""dante_bayes.py -- PRE-REGISTERED (20 Dec 2026, committed before any real-data run): the two "Bayesian trend"
indicators Dante sent, tested two ways.

INDICATORS (ported line by line from the Pine scripts Dante pasted)
  CP  "Bayesian Trend Indicator [ChartPrime]": source hlc3, MA length 60, gap length 20 (fast MAs = 40), signal gap 10.
      For EMA/SMA/DEMA/VWMA (slow 60 and fast 40), sig() scores how far back `source` is still >= the MA (10 bars back
      = 1.0 ... 1 bar back = 0.1, else 0), smoothed by EMA 4. prior = mean of the 4 slow scores, likelihood = mean of
      the 4 fast scores, posterior = p*l / (p*l + (1-p)(1-l)). Signals: posterior crossing 0.5.
  BTP "Bayesian Trend Posterior [forexobroker]": up-bar count u over the last 30 bars, posterior (2+u)/(4+30)
      (Beta(2,2) prior). Regime locks bull at >= 0.55, bear at <= 0.45 (hysteresis). Entry: close crosses EMA 8 in the
      regime's direction, cooldown 4 bars, only when flat or on the other side (its posState).
  Repaint check: both use only closed bars (close[k], MAs of past bars); BTP signals need barstate.isconfirmed. Fine.

TEST A -- FILTER in place of the daily Supertrend(10,3) on the PROVEN Dante system (4h and 8h, new exit, volume >
  1.5x kept), same 25 coins / fees / random control as dante_filter40.py. Daily values from the last COMPLETED day.
    A0 daily ST 10/3 (current, all trades)     A1 daily ST 10/3, only after the Bayesian warm-up (fair baseline)
    A2 daily CP (posterior > 0.5 long, < 0.5 short)    A3 daily BTP regime (bull/bear lock; neutral = no trade)
    A4 daily ST AND daily CP agree             A5 daily ST AND daily BTP agree
  BAR (4 tried): beat A1 in BOTH halves on 4h AND 8h, 4h total R >= 90% of A1's, 4h excess t >= A1's. Then 2019-23.

TEST B -- STANDALONE strategy (each indicator trades its own signals, stop-and-reverse on the opposite signal, enter
  next open, fees 0.085%/side), 4h / 8h / 1D on the same 25 coins 2023-26. Control: 20 random twins per trade (same
  coin, side and holding length, random start). 6 tests, so BAR: monthly-clustered excess t >= 2.5, excess > 0 in both
  halves (split 2025-01-05), average return after fees > 0 in both halves. Then 2019-23.

USAGE  python3 dante_bayes.py [A|B|both] ;  python3 dante_bayes.py --selftest  (standalone engine: random walk must
       fail, planted trend must pass) ;  python3 dante_bayes.py --latest  (BTC values to compare with TradingView)
"""
import sys, math
import numpy as np, pandas as pd
import dante_st_system as D
import dante_filter40 as F40

SPLIT = pd.Timestamp("2025-01-05")
FEE = D.SIDE_FEE


# ---------------------------------------------------------------- indicators (pandas, bar-by-bar equivalent of Pine)
def ema(x, n): return x.ewm(span=n, adjust=False).mean()


def cp_posterior(d, length=60, gap_length=20, gap=10):
    src = (d.high + d.low + d.close) / 3
    vol = d.volume
    L, Lf = length, length - gap_length
    def vwma(n): return (src * vol).rolling(n).sum() / vol.rolling(n).sum()
    e, ef = ema(src, L), ema(src, Lf)
    slow = [e, src.rolling(L).mean(), ema(2 * ema(src, L) - ema(ema(src, L), L), L), vwma(L)]
    fast = [ef, src.rolling(Lf).mean(), ema(2 * ef - ema(ef, Lf), Lf), vwma(Lf)]

    def sig(m):
        val = pd.Series(0.0, index=src.index)
        done = pd.Series(False, index=src.index)
        for k, score in zip(range(gap, gap - 10, -1), np.arange(1.0, 0.0, -0.1)):
            hit = (src >= m.shift(k)) & ~done
            val = val.mask(hit, round(score, 1)); done |= hit
        val = val.where(m.shift(gap).notna())          # Pine: comparisons with na are false -> 0; keep warm-up as na
        return ema(val, 4)
    prior = sum(sig(m) for m in slow) / 4
    like = sum(sig(m) for m in fast) / 4
    post = prior * like / (prior * like + (1 - prior) * (1 - like))
    return post.fillna(0.0).where(prior.notna() & like.notna())


def btp(d, N=30, a=2.0, b=2.0, up=0.55, lo=0.45, ema_len=8, cooldown=4):
    """returns (posterior, regime, buy, sell) as numpy arrays."""
    c = d.close.to_numpy(float); n = len(c)
    upbar = np.r_[0.0, (c[1:] > c[:-1]).astype(float)]
    u = pd.Series(upbar).rolling(N).sum().to_numpy()
    post = (a + u) / (a + b + N)
    reg = np.zeros(n); r = 0
    for i in range(n):
        if np.isfinite(post[i]):
            if post[i] >= up: r = 1
            elif post[i] <= lo: r = -1
        reg[i] = r
    e = ema(d.close, ema_len).to_numpy()
    xu = np.r_[False, (c[1:] > e[1:]) & (c[:-1] <= e[:-1])]
    xd = np.r_[False, (c[1:] < e[1:]) & (c[:-1] >= e[:-1])]
    buy = np.zeros(n, bool); sell = np.zeros(n, bool); pos = 0; last = 0
    for i in range(n):
        ok = (i - last) >= cooldown
        if reg[i] == 1 and xu[i] and pos <= 0 and ok:
            buy[i] = True; pos = 1; last = i
        elif reg[i] == -1 and xd[i] and pos >= 0 and ok:
            sell[i] = True; pos = -1; last = i
    return post, reg, buy, sell


def daily_bars(d1h):
    return d1h.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()


# ---------------------------------------------------------------- TEST A: filter
_base_prep = F40._prep


def make_filter(k):
    def prep(d, d1h, tf):
        P = _base_prep(d, d1h, tf)
        if k == 0: return P
        dd = daily_bars(d1h)
        cp = cp_posterior(dd)
        cp_dir = np.sign(cp - 0.5).where(cp.notna())
        _, reg, _, _ = btp(dd)
        bt_dir = pd.Series(np.where(reg == 0, np.nan, reg), index=dd.index)
        warm = pd.Series(np.where(cp.notna() & bt_dir.notna(), 1.0, np.nan), index=dd.index)
        FD = P["daily"]
        A = lambda s: F40.align(s, d.index, tf)
        if k == 1: f = np.where(np.isfinite(A(warm)), FD, np.nan)
        elif k == 2: f = A(cp_dir)
        elif k == 3: f = A(bt_dir)
        elif k == 4: f = np.where(A(cp_dir) == FD, FD, 0.0)
        else: f = np.where(A(bt_dir) == FD, FD, 0.0)
        P["daily"] = f
        return P
    return prep


A_NAMES = {0: "A0 daily ST (current)", 1: "A1 daily ST after warm-up", 2: "A2 daily CP posterior",
           3: "A3 daily BTP regime", 4: "A4 daily ST + CP agree", 5: "A5 daily ST + BTP agree"}


def stats(df, rcol="r"):
    m = (df[rcol] - df.ctrl).groupby(df.ts.dt.to_period("M")).mean()
    t = m.mean() / (m.std() / math.sqrt(len(m))) if len(m) > 2 and m.std() > 0 else np.nan
    a, b = df[df.ts < SPLIT], df[df.ts >= SPLIT]
    return dict(n=len(df), avg=df[rcol].mean(), h1=a[rcol].mean(), h2=b[rcol].mean(), tot=df[rcol].sum(), t=t,
                x1=(a[rcol] - a.ctrl).mean(), x2=(b[rcol] - b.ctrl).mean())


def test_a():
    res = {}
    for tf in ("4h", "8h"):
        bars, raw = D.load(tf)
        print(f"\n== TEST A {tf}: {len(bars)} coins ==", flush=True)
        for k, nm in A_NAMES.items():
            D.prep = make_filter(k)
            df = D.run(bars, raw, tf, np.random.default_rng(2026))
            if df is None or not len(df): print(f"  {nm}: no trades"); continue
            s = stats(df); res[(tf, k)] = s
            print(f"  {nm:<28} {s['n']:5d} trades  avg {s['avg']:+.3f}R  halves {s['h1']:+.3f} / {s['h2']:+.3f}  "
                  f"total {s['tot']:+5.0f}R  excess t {s['t']:+.2f}", flush=True)
    D.prep = _base_prep
    b4, b8 = res[("4h", 1)], res[("8h", 1)]
    win = [k for k in (2, 3, 4, 5) if ("4h", k) in res and ("8h", k) in res and
           res[("4h", k)]["h1"] > b4["h1"] and res[("4h", k)]["h2"] > b4["h2"] and
           res[("8h", k)]["h1"] > b8["h1"] and res[("8h", k)]["h2"] > b8["h2"] and
           res[("4h", k)]["tot"] >= 0.9 * b4["tot"] and res[("4h", k)]["t"] >= b4["t"]]
    print("\n  PRE-REGISTERED (beat A1 both halves on 4h AND 8h, 4h total >= 90%, 4h t >= A1's): "
          + (", ".join(A_NAMES[k] for k in win) + " -> 2019-23 check" if win else "NONE pass"))


# ---------------------------------------------------------------- TEST B: standalone
def signals(d, which):
    """+1 / -1 on the bar whose close fires the signal, 0 otherwise."""
    if which == "CP":
        p = cp_posterior(d).to_numpy()
        s = np.zeros(len(p))
        prev, cur = p[:-1], p[1:]
        ok = np.isfinite(prev) & np.isfinite(cur)
        s[1:][ok & (prev <= 0.5) & (cur > 0.5)] = 1
        s[1:][ok & (prev >= 0.5) & (cur < 0.5)] = -1
        return s
    _, _, b, se = btp(d)
    return b.astype(float) - se.astype(float)


def trades_from(o, sig):
    """stop-and-reverse: enter next open after a signal, exit next open after the opposite signal."""
    out = []; side = 0; ei = None
    for i in range(len(sig) - 1):
        if sig[i] != 0 and sig[i] != side:
            if side != 0: out.append((ei, i + 1, side))
            side = int(sig[i]); ei = i + 1
    return out


def ret(o, ei, xi, side): return side * (o[xi] / o[ei] - 1) - 2 * FEE


def standalone(bars, which, rg, n_ctrl=20):
    rows = []
    for coin, d in bars.items():
        o = d.open.to_numpy(float); n = len(o)
        for ei, xi, side in trades_from(o, signals(d, which)):
            hold = xi - ei
            if hold < 1 or n - hold - 2 < 2: continue
            st = rg.integers(1, n - hold - 1, n_ctrl)
            ctrl = np.mean([ret(o, s, s + hold, side) for s in st])
            rows.append((d.index[ei], coin, side, ret(o, ei, xi, side), ctrl, hold))
    return pd.DataFrame(rows, columns=["ts", "coin", "side", "r", "ctrl", "bars"]).sort_values("ts")


def verdict_b(s, tmin=2.5):
    return (np.isfinite(s["t"]) and s["t"] >= tmin and s["x1"] > 0 and s["x2"] > 0 and s["h1"] > 0 and s["h2"] > 0)


def test_b():
    for tf in ("4h", "8h", "1D"):
        bars, _ = D.load("1D" if tf == "1D" else tf)
        if tf == "1D":
            bars = {k: v for k, v in bars.items()}
        for which in ("CP", "BTP"):
            df = standalone(bars, which, np.random.default_rng(2027))
            if not len(df): print(f"  {tf} {which}: no trades"); continue
            s = stats(df)
            print(f"  B {tf:<3} {which:<4} {s['n']:5d} trades  avg {s['avg']*100:+.2f}%  halves {s['h1']*100:+.2f} / "
                  f"{s['h2']*100:+.2f}%  vs random {s['x1']*100:+.2f} / {s['x2']*100:+.2f}%  excess t {s['t']:+.2f}  "
                  f"hold {df.bars.median():.0f} bars  -> {'PASS' if verdict_b(s) else 'REJECT'}", flush=True)


# ---------------------------------------------------------------- selftest + latest values
def fake(kind, rg, n=6000):
    idx = pd.date_range("2023-01-01", periods=n, freq="4h")
    if kind == "walk":
        r = rg.normal(0, 0.01, n)
    else:                                   # planted trend: persistent drift regimes of ~150 bars
        drift = np.repeat(rg.choice([-1, 1], n // 150 + 1), 150)[:n] * 0.002
        r = drift + rg.normal(0, 0.01, n)
    c = 100 * np.exp(np.cumsum(r)); o = np.r_[100, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rg.normal(0, 0.003, n))); l = np.minimum(o, c) * (1 - np.abs(rg.normal(0, 0.003, n)))
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=rg.uniform(1, 2, n)), index=idx)


def selftest():
    rg = np.random.default_rng(5)
    ok = True
    for kind, want in (("walk", False), ("trend", True)):
        bars = {f"F{i}": fake(kind, rg) for i in range(20)}
        for which in ("CP", "BTP"):
            s = stats(standalone(bars, which, np.random.default_rng(9)))
            got = verdict_b(s)
            print(f"  selftest {kind:<5} {which:<4} t {s['t']:+.2f}  avg {s['avg']*100:+.2f}%  -> {'PASS' if got else 'REJECT'}"
                  f"  (want {'PASS' if want else 'REJECT'})")
            ok &= (got == want)
    print("  SELFTEST", "OK" if ok else "FAILED"); return ok


def latest():
    bars, raw = D.load("4h")
    coin = "BTC" if "BTC" in raw else sorted(raw)[0]
    d1h = raw[coin]; dd = daily_bars(d1h); b4 = bars[coin]
    for lab, d in (("1D", dd.iloc[:-1]), ("4h", b4.iloc[:-1])):
        p = cp_posterior(d); post, reg, _, _ = btp(d)
        print(f"  {coin} {lab} last closed bar {d.index[-1]}: CP P(up) {p.iloc[-1]*100:.1f}%   BTP P(up) {post[-1]:.3f}  "
              f"regime {'BULL' if reg[-1] == 1 else 'BEAR' if reg[-1] == -1 else 'NEUTRAL'}")


if __name__ == "__main__":
    if "--selftest" in sys.argv: sys.exit(0 if selftest() else 1)
    if "--latest" in sys.argv: latest(); sys.exit(0)
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("A", "both"): test_a()
    if what in ("B", "both"): print("\n== TEST B standalone =="); test_b()
