#!/usr/bin/env python3
"""star_pair.py -- PRE-REGISTERED 1 Jan 2027, before any 2019-23 result. The daily star longs NEXT TO the 8h Supertrend system.
STAR    buy at the daily close when trend 10/40, Supertrend + structure and Turtle S2 first all point up and the coin is in the top 6 by 21-day
        return; size 1/(20-day volatility); sell at the close when any of the four drops. No stop. 0.085% a side + 0.03% a day funding.
SIZE    star book gets the same volatility as the 8h book, from past data only. Marked every 4h.
PASS    sized to a 25% worst fall of the real account on 2019-23: 8h + star (no bank half) grows more than 8h alone in both halves AND in >= 90% of
        2,000 paired quarter resamples. One try, no retuning.
SEEN    2023-26: +49.1%/yr vs +18.1% (92%); without the star best 3 trades +16.0%, so no gain at all. One ZEC trade is about half of it.
INFO    with bank half, star without its best 3 trades, 21-day momentum 6/6 in place of star (no funding on 2019-23).
USAGE   python3 star_pair.py --hist | no flag = 2023-26      (needs agree_book, star_hist, more_risk, exit_bank, risk_cap, dante_st_hist)"""
import sys; HIST="--hist" in sys.argv; sys.argv=sys.argv[:1]
import numpy as np, pandas as pd, risk_cap as C, exit_bank as X, more_risk as Q, star_hist as H
def star(D,names,days,b4,G):
    n=len(G); x=np.zeros(n)
    for t in D.itertuples():
        a=G.searchsorted(days[t.a]+pd.Timedelta(days=1)); b=min(G.searchsorted(days[t.b]+pd.Timedelta(days=1)),n)
        if b<=a or a<1: continue
        p=b4[names[t.j]].close.reindex(G[a-1:b]).ffill().to_numpy()
        if not np.isfinite(p[0]): continue
        v=100*t.q*(p[1:]/p[0]-1); i=np.diff(np.r_[0,v]); i[0]-=100*t.q*C.FEE; i[-1]-=100*t.q*C.FEE*p[-1]/p[0]; x[a:b]+=i-.03/6*t.q*p[:-1]/p[0]
    return x
def main(load):
    b4,b8,split=load(); T,M,G=C.build(b4,b8); n=len(G); w=np.where(T.h==8,T.k.to_numpy(float),0.); live=Q.live(T,M,n,w); P=X.bank(T,M,w,3.0,n); C.T_R=np.array([m[0][-1] for m in P]); bank=np.diff(C.curve(T,P,n,w)[0])
    data={}
    for c,d in b4.items():
        z=d.resample("1D").agg(C.AGG).dropna(); z=z[z.high>z.low]
        if len(z)>120: data[c]=z[["high","low","close"]]
    S,Cl,V=H.prep(data); D,_=H.trades(S,Cl,V,"TICK"); N=list(Cl.columns); y=(D.q*D.r).to_numpy(); s=star(D,N,Cl.index,b4,G); s3=star(D.drop(D.index[np.argsort(-y)[:3]]),N,Cl.index,b4,G)
    cols=sorted(b4); px=pd.DataFrame({c:b4[c].close for c in cols}).reindex(G); R=px.ffill(limit=6).pct_change(fill_method=None).clip(-.9,3).to_numpy(); days=pd.DatetimeIndex(sorted(set(G.floor("D")))); cd=px.resample("1D").last().reindex(days); mo=Q.leg(cd/cd.shift(21)-1,None,R,days.get_indexer(G.floor("D")),6)
    print(f"\n== 8h + STAR, {'2019-23, never seen' if HIST else '2023-26'}: {len(b4)} coins, {len(D)} star trades, win {100*(D.r>0).mean():.0f}%, avg {100*D.r.mean():+.1f}%; best 3 on {', '.join(N[D.j.iloc[k]] for k in np.argsort(-y)[:3])} =="); ok=False
    for nm,m in (("no bank half",live),("with bank half",bank)):
        o=Q.judge({"LIVE":m,"8h + star":m+Q.sized(s,m),"8h + star, best 3 removed":m+Q.sized(s3,m),"8h + momentum":m+Q.sized(mo,m)},G,split,True); print(f"  {nm}, sized for a 25% worst fall")
        for k,r in o.items(): print(f"     {'8h alone' if k=='LIVE' else k:<27}{r['y']:+6.1f}%/yr  halves {r['y1']:+6.1f} / {r['y2']:+6.1f}  beats 8h alone in {100*r['p']:3.0f}%")
        if m is live: ok=o["8h + star"]["ok"]
    print(f"\n  {'PRE-REGISTERED VERDICT, 8h + star' if HIST else 'in-sample'}: {'PASS' if ok else 'REJECT'}")
if __name__=="__main__": main(C.load_hist if HIST else C.load_local)
