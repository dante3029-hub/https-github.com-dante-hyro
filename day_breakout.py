#!/usr/bin/env python3
"""day_breakout.py -- PRE-REGISTERED 1 Jan 2027. Simple day trade, nothing held overnight (UTC), so it can't live on one giant trend.
RULE    each UTC day and coin: long if price rises above the day's open + 0.5 x yesterday's range, short if it falls below open - 0.5 x range; first
        one only; out at the day's close. Equal size. Fill at the level (or the hour's open if past it). 0.085% a side.
PASS    monthly t > 2.5, > 0 in both halves (split 2025-01-05), and still profitable without its best 1% of trades. 2023-26 first, then 2019-23.
USAGE   python3 day_breakout.py"""
import os, numpy as np, pandas as pd
R=[]; O=[]
for f in sorted(os.listdir("taker_data")):
    c=f.split("_")[0]
    if c.startswith("1000") and os.path.exists(f"taker_data/{f[4:]}"): continue
    k=pd.read_csv(f"taker_data/{f}",usecols=["open_time","open","high","low","close"]); k.index=pd.to_datetime(k.open_time,unit="ms"); k=k[~k.index.duplicated()].sort_index(); g=k.groupby(k.index.floor("D")); d=g.agg(o=("open","first"),h=("high","max"),l=("low","min"),c=("close","last"),n=("open","size")); rg=(d.h-d.l).shift(1).where(d.n.shift(1)==24); up=(d.o+.5*rg).reindex(k.index.floor("D")).to_numpy(); dn=(d.o-.5*rg).reindex(k.index.floor("D")).to_numpy(); day=k.index.floor("D")
    a,b=k.high.to_numpy()>=up,k.low.to_numpy()<=dn; z=pd.DataFrame(dict(day=day,a=a,b=b,o=k.open.to_numpy(),up=up,dn=dn)); z=z[z.a|z.b].groupby("day").first(); z=z[~(z.a&z.b)]; z=z.join(d[["c","n"]]); z=z[z.n==24]; s=np.where(z.a,1,-1); e=np.where(z.a,np.maximum(z.o,z.up),np.minimum(z.o,z.dn)); R.append(pd.DataFrame(dict(coin=c,day=z.index,s=s,g=s*(z.c.to_numpy()/e-1))))
T=pd.concat(R); T["r"]=T.g-.0017; m=T.groupby("day").r.mean(); M=m.groupby(m.index.to_period("M")).sum(); t=M.mean()/(M.std()/len(M)**.5); h=T.day<"2025-01-05"; q=T.r.sort_values().iloc[:-max(1,len(T)//100)]
print(f"{len(T)} trades, win {100*(T.r>0).mean():.0f}%, before costs {100*T.g.mean():+.3f}%, after {100*T.r.mean():+.3f}% | t {t:+.2f} | halves {100*T.r[h].mean():+.3f} / {100*T.r[~h].mean():+.3f} | without best 1% {100*q.mean():+.3f}% | long {100*T.r[T.s>0].mean():+.3f} short {100*T.r[T.s<0].mean():+.3f}"); print("VERDICT:","PASS" if t>2.5 and T.r[h].mean()>0 and T.r[~h].mean()>0 and q.mean()>0 else "REJECT")
