#!/usr/bin/env python3
"""add_winners.py -- PRE-REGISTERED 1 Jan 2027, before any result. Adding to winning trades on the live 4h + 8h system. First entry, stop and exit unchanged;
the added part uses the same stop and exit. Adds are decided and filled on a 4h close and pay their own 0.085% a side. R = the first entry's risk.
 ADDHALF  buy half as much again at +1R   | ADDFULL  double up at +1R   | LADDER  half more at +1R, +2R and +3R
 FREE     double up once the stop has passed the entry (the first part can no longer lose)
JUDGED   as exit_bank.py: open trades counted, scaled to LIVE's worst drop. 2023-26 picks at most ONE (most profit at the same drop, ahead in both
         halves); on 2019-23 it must be ahead in both halves and in >= 90% of 2,000 resamples. One try.
STAR     (info, 2023-26) the same on the daily star longs, R = 3 daily volatilities, sell when a tick drops.
USAGE    python3 add_winners.py | --hist --pick NAME | --selftest"""
import sys; ARG=sys.argv[:]
import numpy as np, pandas as pd, risk_cap as C, exit_bank as X
RULES=["LIVE","ADDHALF","ADDFULL","LADDER","FREE"]; PLAN={"ADDHALF":[(1,.5)],"ADDFULL":[(1,1.)],"LADDER":[(1,.5),(2,.5),(3,.5)]}
def add(m,rule,cost):
    mk,wo,rk=m; n=len(mk); ev=[]
    if rule=="FREE":
        z=np.flatnonzero((rk[1:n]<=0)&(mk[:n-1]>0)); ev=[(z[0],1.)] if len(z) else []                # rk[t+1] = risk open after candle t's close
    else:
        for lv,s in PLAN[rule]:
            z=np.flatnonzero(mk[:n-1]>=lv); ev+=[(z[0],s)] if len(z) else []
    v,w=mk.copy(),wo.copy()
    for t,s in ev: v[t+1:]+=s*(mk[t+1:]-mk[t]-cost); w[t+1:]+=s*(wo[t+1:]-mk[t]-cost)
    return v,np.minimum(v,w),rk
def paths(T,M,rule): return M if rule=="LIVE" else [add(m,rule,c) for m,c in zip(M,(2*C.FEE*T.e/T.full).to_numpy())]
def compare(T,M,G,split,quiet=False):
    old=X.RULES,X.paths; X.RULES,X.paths=RULES,paths
    try: return X.compare(T,M,G,split,quiet)
    finally: X.RULES,X.paths=old
def best(res): c=[v for v in RULES[1:] if res[v]["y1"]>res["LIVE"]["y1"] and res[v]["y2"]>res["LIVE"]["y2"]]; return max(c,key=lambda v:res[v]["y"]) if c else None
def selftest():
    for plant in (True,False):
        print("planted: trades up 1R keep running (adding must win)" if plant else "no memory, same average profit (adding must not reach 0.90 as a rule)")
        for seed in range(5):
            g=np.random.default_rng(seed); G=pd.date_range("2020",periods=6570,freq="4h"); rows=[]; M=[]
            for _ in range(900):
                a=int(g.integers(0,6480)); L=60; d=np.cumsum(g.normal(0 if plant else .004,.15,L))
                if plant:
                    z=np.flatnonzero(d>=1)
                    if len(z): d[z[0]+1:]+=np.arange(1,L-z[0])*.06
                rows.append((a,a+L,d[-1],.5,1.,20.)); M.append((d,d,np.ones(L)))
            i=np.argsort([r[0] for r in rows],kind="stable"); T=pd.DataFrame([rows[k] for k in i],columns=["a","b","r","k","full","e"]); T["full"]=1.; T["e"]=5.; r=compare(T,[M[k] for k in i],G,G[3285],True); print("  ",{v:round(float(r[v]["p"]),2) for v in RULES[1:4]})
def star():
    sys.argv=["x"]; import star_bank as B; S,c0,V=B.signals(); s,c,v=S.clip(lower=0).to_numpy(),c0.to_numpy(),V.to_numpy(); print("\n  STAR longs (info, 2023-26), at the same worst drop:"); base=None; h=(S.index<B.MID)
    for rule in RULES[:4]:
        E=np.zeros(len(s))
        for j in range(s.shape[1]):
            t=1
            while t<len(s)-1:
                if s[t,j] and not s[t-1,j] and np.isfinite(c[t,j]) and v[t,j]>0:
                    u=t+1
                    while u<len(s)-1 and s[u,j] and np.isfinite(c[u,j]): u+=1
                    R=3*v[t,j]; q=min(.02/v[t,j],2)*R; p=pd.Series(c[t+1:u+1,j]).ffill().to_numpy(); mk=(p/c[t,j]-1-.0017)/R; x=mk if rule=="LIVE" else add((mk,mk,np.ones(len(mk))),rule,.0017/R)[0]; E[t+1:u+1]+=q*x; E[u+1:]+=q*x[-1]; t=u
                t+=1
        d=(E-np.maximum.accumulate(E)).min(); base=base or (d,.15/(np.diff(E).std()*365**.5)); z=base[0]/d*base[1]*100; n1,n2=(h.sum()-70)/365,(~h).sum()/365; e1=E[h][-1]; print(f"  {rule:<8} {E[-1]*z/(n1+n2):+6.1f}%/yr  halves {e1*z/n1:+.1f} / {(E[-1]-e1)*z/n2:+.1f}   drop {d*z:.1f}%")
if __name__=="__main__":
    if "--selftest" in ARG: selftest(); sys.exit()
    H="--hist" in ARG; b4,b8,split=(C.load_hist if H else C.load_local)(); T,M,G=C.build(b4,b8); print(f"\n== ADDING TO WINNERS, {'2019-23' if H else '2023-26'}: {len(b4)} coins, {len(T)} trades =="); res=compare(T,M,G,split); L=res["LIVE"]
    if H:
        if "--pick" in ARG: R=res[ARG[ARG.index("--pick")+1]]; print("\n  PRE-REGISTERED VERDICT:","PASS" if R["y1"]>L["y1"] and R["y2"]>L["y2"] and R["p"]>=.9 else "REJECT")
    else: print("\n  PICK to take to 2019-23:",best(res)); star()
