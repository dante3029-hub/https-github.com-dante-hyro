"""parity_test.py -- does dante_notify.py find exactly the backtest's trades? Compares entry signals on the
backtest's own data (dante_st_system.load: 25 coins, 2023-26) for 4h and 8h (new exit) and 12h (original exit)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/tmp/rb"); sys.path.insert(0, "/tmp/rb/notifier")
import dante_st_system as D, dante_exit_test as X, dante_notify as N
for tf, orig in (("4h", False), ("8h", False), ("12h", True)):
    bars, raw = D.load(tf)
    D.simulate = X.VARIANTS["A as verified"] if orig else X.VARIANTS["B no TP1, ST flip only"]
    bt = D.run(bars, raw, tf, np.random.default_rng(1), n_ctrl=1)
    bt_set = {(r.coin, r.ts) for r in bt.itertuples()}
    nt_set = set(); exits = 0
    for coin, d in bars.items():
        daily = raw[coin].resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        ev = N.dante_events(d[["open", "high", "low", "close", "volume"]], daily, tf, original_exit=orig)
        for i, kind, info in ev:
            if kind == "SIGNAL" and not info.get("skipped") and i < len(d) - 2:
                nt_set.add((coin, d.index[i]))
            exits += kind in ("EXIT", "STOP")
    both = bt_set & nt_set
    print(f"{tf}: backtest {len(bt_set)} trades, notifier {len(nt_set)} signals, matching {len(both)}, "
          f"only backtest {len(bt_set - nt_set)}, only notifier {len(nt_set - bt_set)}, exits/stops {exits}")
