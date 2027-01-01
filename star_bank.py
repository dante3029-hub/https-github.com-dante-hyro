#!/usr/bin/env python3
"""star_bank.py -- EXPLORATORY, 2023-26 only (1 Jan 2027). Does "bank half" help the daily star signal (trend 10/40 + ST+structure + Turtle S2 all agree +
momentum top/bottom 6)? Rules written before the run:
 entry at the daily close the star first appears; size = 1 / (20-day volatility), fixed at entry; 0.085% a side.
 exits  TICK leave when any tick drops | 7D leave after 7 days (the Discord rule)
 BANK   when all open trades together are up X, sell half of each. X is set as on the 4h/8h system: same multiple of the book's own yearly
        volatility (10% trigger / that system's volatility). Half and double X shown as neighbours.
 Compared at the same worst drop (open trades counted at daily closes). Both halves shown (split 2025-01-05)."""
import sys; sys.argv=["x"]
import numpy as np, pandas as pd, agree_book as A, risk_cap as K
MID=pd.Timestamp("2025-01-05"); FEE=.00085
def signals():
    data={k:v for k,v in A.load().items() if k not in ("1000PEPE","1000SHIB")}; idx=pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in data.values()]))); N=list(data)
    F=lambda k: pd.DataFrame({c:data[c][k] for c in N}).reindex(idx); H,L,C=F("high"),F("low"),F("close"); per=lambda f: pd.DataFrame({k:f(H[k].to_numpy(),L[k].to_numpy(),C[k].to_numpy()) for k in N},index=idx)
    t=np.sign(C.rolling(10).mean()-C.rolling(40).mean()); st,ms,tu=per(A.supertrend_dir),per(A.structure),per(A.turtle); sts=st.where(st==ms,0.).where(ms.notna()&st.notna())
    mom=C/C.shift(21)-1; n=mom.notna().sum(axis=1); rk=mom.rank(axis=1,ascending=False); ok=(n>=12).to_numpy()[:,None]
    S=((t==1)&(sts==1)&(tu==1)&rk.le(6)&ok).astype(float)-((t==-1)&(sts==-1)&(tu==-1)&rk.gt(n-6,axis=0)&mom.notna()&ok).astype(float)
    return S,C.ffill(limit=3),C.pct_change(fill_method=None).rolling(20).std()
def run(S,C,V,exit_,lim=None):
    s,c,v=S.to_numpy(),C.to_numpy(),V.to_numpy(); T,n=s.shape; pos={}; cash=0.; E=np.zeros(T); res=[]; trig=0
    for t in range(1,T):
        for j in list(pos):
            p=pos[j]
            if np.isfinite(c[t,j]): p[4]=c[t,j]
            p[5]+=1
            if (s[t,j]!=p[0] if exit_=="TICK" else p[5]>=7) or not np.isfinite(c[t,j]):
                g=p[2]*(p[0]*(p[4]/p[1]-1)-2*FEE); cash+=g; res.append((p[6]+g)/p[3]); del pos[j]
        for j in np.flatnonzero((s[t]!=0)&(s[t]!=s[t-1])):
            if j not in pos and np.isfinite(c[t,j]) and v[t,j]>0: q=min(.02/v[t,j],2); pos[j]=[s[t,j],c[t,j],q,q,c[t,j],0,0.]
        o={j:p[2]*(p[0]*(p[4]/p[1]-1)-2*FEE) for j,p in pos.items()}; op=sum(o.values()); E[t]=cash+op
        if lim and op>=lim:
            trig+=1
            for j,p in pos.items(): cash+=o[j]/2; p[6]+=o[j]/2; p[2]/=2
    return pd.Series(E,S.index),np.array(res),trig
if __name__=="__main__":
    a,b,_=K.load_local(); T,M,G=K.build(a,b); K.T_R=T.r.to_numpy(); e,_=K.curve(T,M,len(G),T.k.to_numpy(float)); vl=np.diff(e[::6]).std()*365**.5; mult=10/vl; print(f"4h/8h book: yearly volatility {vl:.0f}%, so the trigger is {mult:.2f}x yearly volatility")
    S,C,V=signals(); yr=(S.index[-1]-S.index[70]).days/365
    for side,Q in (("LONGS ONLY",S.clip(lower=0)),("LONG + SHORT",S)):
        for ex in ("TICK","7D"):
            E0,r0,_=run(Q,C,V,ex); vol=E0.diff().std()*365**.5; k=.15/vol; d0=(E0-E0.cummax()).min()
            for nm,m in (("no bank",None),("BANK",mult),("bank at half the level",mult/2),("bank at double",mult*2)):
                E,r,tr=run(Q,C,V,ex,None if m is None else m*vol); d=(E-E.cummax()).min(); z=d0/d; f=lambda q:E[q].iloc[-1]-E[q].iloc[0]; h=E.index<MID; y1,y2=(h.sum()-70)/365,(~h).sum()/365
                print(f"{side:<13}{ex:<5}{nm:<24}{len(r):4d} trades win {100*(r>0).mean():2.0f}% | at 15% vol size: {100*k*E.iloc[-1]/yr:+5.1f}%/yr drop {100*k*d:5.1f}% | same drop: {100*k*z*E.iloc[-1]/yr:+5.1f}%/yr halves {100*k*z*f(h)/y1:+5.1f}/{100*k*z*f(~h)/y2:+5.1f} | sell-downs {tr}")
