"""dante_1h_choch.py -- 19 Dec 2026, Dante asked: does 1h work with a CHoCH exit (not BOS & CHoCH)? Dante's system on
1h (ST(10,3) flip + volume > 1.5x, 0.25 ATR line stop), exits: B ST flip (current), C CHoCH only (fixed stop),
E CHoCH or ST flip; each with and without the daily filter. 25 coins, 2023-26, fees, random control.
Same exit code as dante_exit_test.py (row 126). A pass needs t > 2.3 (6 cells) and both halves > 0."""
import numpy as np
import dante_st_system as D
import dante_exit_test as X
_prep = D.prep
def nofilter(d, d1h, tf):
    P = _prep(d, d1h, tf); P["daily"] = P["tr"].astype(float); return P
bars, raw = D.load("1h")
for flab, pf in (("with daily filter", _prep), ("NO daily filter", nofilter)):
    for v in ("B no TP1, ST flip only", "C no TP1, CHoCH only", "E no TP1, CHoCH or flip"):
        D.prep = pf; D.simulate = X.VARIANTS[v]
        D.report(f"1h {flab:<17} exit {v[:1]} {v.split(', ',1)[1]:<15}", D.run(bars, raw, "1h", np.random.default_rng(2026)), tmin=2.3)
