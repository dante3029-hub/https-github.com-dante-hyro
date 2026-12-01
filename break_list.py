"""break_list.py -- every ChartPrime Break Res signal on the daily chart, with what happened next,
so the dates can be checked against TradingView by eye."""
import sys, numpy as np, pandas as pd
import hist_breaks as HB, event_audit as EA
coins = sys.argv[1:] or ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
allr = []
for coin in coins:
    d = EA.load_bars(coin, 1).resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    print(f"\n  {coin}  Break Res (label on the close of the day shown; you buy the next open)")
    print(f"  {'label day':<12}{'buy price':>11}{'+5d':>8}{'+10d':>8}{'+20d':>8}{'best in 20d':>13}{'worst in 20d':>14}")
    for eb, side in sorted(HB.signals(o, h, l, c, v)):
        if side < 0 or eb + 1 >= len(c): continue
        e = o[eb]; f = lambda k: (c[min(eb + k - 1, len(c) - 1)] / e - 1) * 100
        w = slice(eb, min(eb + 20, len(c)))
        r = (f(5), f(10), f(20), (h[w].max() / e - 1) * 100, (l[w].min() / e - 1) * 100); allr.append(r)
        print(f"  {str(d.index[eb-1].date()):<12}{e:>11.4g}{r[0]:>+7.1f}%{r[1]:>+7.1f}%{r[2]:>+7.1f}%{r[3]:>+12.1f}%{r[4]:>+13.1f}%")
a = np.array(allr)
print(f"\n  all {len(a)}: avg +20d {a[:,2].mean():+.1f}%, up after 20d {(a[:,2]>0).mean()*100:.0f}%, "
      f"avg best {a[:,3].mean():+.1f}%, avg worst {a[:,4].mean():+.1f}%")
