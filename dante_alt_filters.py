"""dante_alt_filters.py -- PRE-REGISTERED (17 Dec 2026, committed before running): can another filter REPLACE the daily
Supertrend on the PROVEN Dante system (4h and 8h, new exit, volume > 1.5x kept)? 25 coins, 2023-26, same fees/control.
FILTERS  FD daily Supertrend (current)  F0 none  F1 12h Supertrend  F2 EMA 200 on the chart timeframe
         F3 Choppiness(14) < 50  F4 ADX(14) > 25
BAR  a filter replaces the daily only if, on that timeframe, its avg R beats FD in BOTH halves and excess t > 2.3;
     then it must pass 2019-23 before use."""
import numpy as np, pandas as pd
import dante_st_system as D, dante_exit_test as X, htf_st as HS
import dante_1h_filters as F          # reuses adx(), chop() (that module only runs its test under __main__? no: guard below)
