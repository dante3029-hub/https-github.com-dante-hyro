"""s1_robust.py -- INFORMATION ONLY (not used to pick settings): is S1 residual momentum a knife-edge?
Vary one setting at a time around the pre-registered version; yearly results; longs vs shorts; fees; hedge on/off."""
import math, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import side_hunt as S
C, H, L = S.load_daily(); idx = C.index
R = C.pct_change(fill_method=None).clip(-0.9, 3.0); avail = C.notna()
M = R.mean(axis=1).where(R.notna().sum(axis=1) >= 10)
Fd = S.load_funding(idx); Fd = Fd[[c for c in Fd.columns if c in C.columns]]
def run(look=21, k=6, hold=7, bwin=60, hedge=True, side="both", ret_w=False):
    beta, Mb = S.roll_beta(R, M, n=bwin, mp=int(bwin * 2 / 3))
    E = R - beta.shift(1) * Mb
    sc = E.rolling(look, min_periods=int(look * 0.7)).sum()
    top, bot = S.top_bottom(sc, k=k, minn=2 * k)
    d = (top.astype(float) if side != "short" else 0 * top) - (bot.astype(float) if side != "long" else 0 * bot)
    w = S.slices(d, hold) * (0.5 / k)
    if hedge: w = S.hedge(w, beta, avail)
    p = S.from_active(S.pnl(w, R, Fd), w)
    return (p, w) if ret_w else p
def line(nm, p):
    h1, h2 = S.halves(p)
    print(f"  {nm:<34} Sharpe {S.sh(p):5.2f}  halves {h1:5.2f} / {h2:5.2f}  t {S.tmon(p):+5.2f}")
print("\n-- pre-registered --"); base, wb = run(ret_w=True); line("S1 (21d, top/bottom 6, hold 7, beta 60)", base)
print("-- one setting at a time --")
for nm, kw in [("lookback 14d", dict(look=14)), ("lookback 28d", dict(look=28)), ("top/bottom 4", dict(k=4)),
               ("top/bottom 8", dict(k=8)), ("hold 5d", dict(hold=5)), ("hold 10d", dict(hold=10)),
               ("beta window 30d", dict(bwin=30)), ("beta window 90d", dict(bwin=90)), ("NO beta hedge", dict(hedge=False))]:
    line(nm, run(**kw))
print("-- sides --"); line("longs only (hedged)", run(side="long")); line("shorts only (hedged)", run(side="short"))
print("-- by year --")
print("  " + "  ".join(f"{y}: {S.sh(g):+.2f} ({g.sum()*100:+.1f}%)" for y, g in base.groupby(base.index.year)))
fees = wb.fillna(0).diff().abs().sum(axis=1) * S.FEE
print(f"-- fees {fees[base.index].mean()*36500:.1f}%/yr on {base.mean()*36500 + fees[base.index].mean()*36500:.1f}%/yr gross "
      f"(at 0.5 gross per side); months up {int((base.resample('ME').sum() > 0).sum())}/{len(base.resample('ME').sum())}")
