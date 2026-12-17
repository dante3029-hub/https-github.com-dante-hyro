"""dante_1h_nofilter.py -- Dante's system (new exit: no TP1, exit on main ST flip) on 1h, WITH vs WITHOUT the daily
Supertrend filter (volume filter kept). 2023-26, 25 coins, same fees/control as dante_st_system.py. Asked 17 Dec 2026."""
import numpy as np
import dante_st_system as D
import dante_exit_test as X
D.simulate = X.VARIANTS["B no TP1, ST flip only"]
_prep = D.prep
def prep_nofilter(d, d1h, tf):
    P = _prep(d, d1h, tf); P["daily"] = P["tr"].astype(float); return P
bars, raw = D.load("1h")
for lab, pf in (("1h WITH daily filter", _prep), ("1h WITHOUT daily filter", prep_nofilter)):
    D.prep = pf
    df = D.report(lab, D.run(bars, raw, "1h", np.random.default_rng(2026)))
    if df is not None:
        fee_r = (2 * D.SIDE_FEE / df.pct)
        print(f"        trades/week {len(df) / ((df.ts.max() - df.ts.min()).days / 7):.1f}, fees per trade ~{fee_r.median():.3f}R, "
              f"avg R before fees {df.r.mean() + fee_r.mean():+.3f}R, win {100 * (df.r > 0).mean():.0f}%", flush=True)
