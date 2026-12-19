#!/usr/bin/env python3
"""circus_norules.py -- Dante's change (20 Dec 2026): Circus easy acts with NO consistency rule and NO risk cap.
Same acts, data, seeds and trader styles as `circus_fun.py easy`; only risk=None, consist=False.
Normal traders still risk 1% a trade (that's how they trade); the gambler sizes to the loss limits only.
USAGE  python3 circus_norules.py [attempts, default 3000]"""
import sys
import circus_fun as F
_orig = F.act_rules_easy
def no_rules():
    return {k: dict(v, risk=None, consist=False) for k, v in _orig().items()}
F.act_rules_easy = no_rules
F.F_NORULES = True
if "easy" not in sys.argv: sys.argv.append("easy")
F.main()
