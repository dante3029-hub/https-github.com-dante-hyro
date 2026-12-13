"""mom_disagree_fwd.py -- after a coin is a momentum LONG pick while its own trend leg is SHORT (like BCH, 13 Dec 2026),
does it pump? Forward returns over 1 / 3 / 7 days from the close where both are known, absolute and vs the average coin.
Compared with momentum longs whose trend agrees. Monthly-clustered t. Reuses mom_agree.py's data and systems."""
import io, contextlib, math, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import warnings; warnings.filterwarnings("ignore")
    import mom_agree as MA
C, mom, leg = MA.C, MA.mom, MA.leg
rk = mom.rank(axis=1, ascending=False); cnt = mom.notna().sum(axis=1)
top = rk.le(6) & (cnt >= 12).values[:, None]
bot = rk.gt(cnt.values[:, None] - 6) & mom.notna() & (cnt >= 12).values[:, None]
groups = {"momentum LONG, trend SHORT (BCH now)": top & leg.lt(0), "momentum LONG, trend LONG": top & leg.gt(0),
          "momentum SHORT, trend LONG": bot & leg.gt(0), "momentum SHORT, trend SHORT": bot & leg.lt(0)}
print()
for h in (1, 3, 7):
    fwd = C.shift(-h) / C - 1
    rel = fwd.sub(fwd.mean(axis=1), axis=0)
    print(f"  next {h} day{'s' if h>1 else ''}:")
    for name, g in groups.items():
        a = fwd[g].stack().dropna(); r = rel[g].stack().dropna()
        m = r.groupby(r.index.get_level_values(0).to_period("M")).mean()
        t = m.mean() / m.std(ddof=1) * math.sqrt(len(m))
        print(f"    {name:<38} n {len(a):5d}  avg move {a.mean()*100:+6.2f}%  up {(a>0).mean()*100:3.0f}%"
              f"  vs avg coin {r.mean()*100:+6.2f}%  t {t:+.2f}")
    print()
