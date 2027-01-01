#!/usr/bin/env python3
"""slow_signals.py -- rules written 1 Jan 2027 before any result. Three signals x three timeframes (8h, 12h, daily), with and without bank half.
 ST      Dante's Supertrend system: 10/3 flip + daily Supertrend agrees + volume > 1.5x; stop 0.25 ATR past the line, trailing; out on the flip
 STRUCT  Supertrend 10/3 and market structure (last break of a 3-bar swing) agree; out when they stop agreeing; no stop
 TURTLE  Turtle S2: 55-candle breakout; out at the opposite 20-candle extreme or 2N against the entry (on the close)
 ALL     the three together in one account, same risk each
Enter / leave at the next open. 0.085% a side, +0.10% on ST stops. Size: ST by its stop; STRUCT and TURTLE by 2N (N = 20-candle average range).
BANK    sell half of every open trade when together they are up X; X = the 4h + 8h rule (10%) scaled to each book's own daily volatility. Fixed.
JUDGED  each sized to a 25% worst fall of the real account (open trades counted). A cell is a CANDIDATE for 2019-23 only if, with or without bank
        half, it earns more than 8h ST in the same form in both halves and in >= 90% of 2,000 paired resamples. 11 cells compared, so expect
        one lucky-looking cell. Funding not charged (matters more for slow trades).
USAGE   python3 slow_signals.py"""
import sys; sys.argv=sys.argv[:1]
import numpy as np, pandas as pd, risk_cap as C, exit_bank as X, more_risk as Q, agree_book as A, dante_st_hist as D
FEE=C.FEE; H4=pd.Timedelta("4h")
def st_trades(d,d4,h):
    P=D.prep(d,d4,"1D" if h==24 else f"{h}h"); o,hi,lo,c,tr=(P[k] for k in("o","h","l","c","tr")); n=len(d); busy=-1
    for i in range(21,n-2):
        s=int(tr[i])
        if i<=busy or s==tr[i-1] or s==0 or tr[i-1]==0 or P["daily"][i]!=s or not P["v"][i]>1.5*P["vavg"][i]: continue
        st=D.stop_from_line(P,i,s); q=C.trade(P,i,s,st) if np.isfinite(st) else None
        if q is None: continue
        r,busy,lock,e,full=q; lv=st if not lock else e+s*lock[-1]*full; hit=(lo[busy]<=lv) if s>0 else (hi[busy]>=lv); flip=busy-1>=i+1 and tr[busy-1]==-s; yield s,i+1,busy,r,e,full,(None if flip or not hit else lv)
def state_trades(d,pos):
    o=d.open.to_numpy(); h,l,c=(d[k].to_numpy() for k in("high","low","close")); pc=np.r_[np.nan,c[:-1]]; N=pd.Series(np.fmax(h-l,np.fmax(abs(h-pc),abs(l-pc)))).rolling(20).mean().to_numpy(); p=np.nan_to_num(pos); n=len(c); i=1
    while i<n-2:
        if p[i]!=0 and p[i]!=p[i-1] and np.isfinite(N[i]) and N[i]>0:
            s=int(p[i]); j=i+1
            while j<n-1 and p[j]==s: j+=1
            x=min(j+1,n-1); e=o[i+1]; full=2*N[i]; yield s,i+1,x,(s*(o[x]-e)-2*FEE*e)/full,e,full,None; i=j
        else: i+=1
def cell(b4,sys_,h):
    rows=[]; 
    for coin,d4 in b4.items():
        d=d4 if h==4 else d4.resample("1D" if h==24 else f"{h}h").agg(C.AGG).dropna()
        if len(d)<150: continue
        if sys_=="ST": it=st_trades(d,d4,h)
        else:
            a=[d[k].to_numpy(float) for k in("high","low","close")]
            if sys_=="TURTLE": pos=A.turtle(*a)
            else: s,m=A.supertrend_dir(*a),A.structure(*a); pos=np.where(s==m,s,0.)
            it=state_trades(d,pos)
        for s,f,x,r,e,full,lv in it: rows.append((coin,s,d.index[f],d.index[x],r,e,full,lv,h))
    return rows
def assemble(rows,b4,G):
    T=pd.DataFrame(rows,columns="coin side inn xo r e full lv h".split()).sort_values(["inn","coin"],kind="stable").reset_index(drop=True); T["k"]=.5; a=G.searchsorted(T.inn); b=[]; M=[]
    for i,x in enumerate(T.itertuples()):
        d=b4[x.coin]; end=x.xo
        if x.lv is not None and np.isfinite(x.lv):                                  # stop: the first 4h candle of the exit bar that touches it
            w=d.loc[x.xo:x.xo+pd.Timedelta(hours=x.h)-H4]; z=w.index[(w.low<=x.lv*(1+1e-9)) if x.side>0 else (w.high>=x.lv*(1-1e-9))]; end=(z[0] if len(z) else x.xo)+H4
        y=max(G.searchsorted(end),a[i]+1); w=d.close.reindex(G[a[i]:y]); mk=(x.side*(w.to_numpy()-x.e)/x.full-2*FEE*x.e/x.full); mk=pd.Series(mk).ffill().fillna(0).to_numpy().copy(); mk[-1]=x.r; b.append(y); M.append((mk,mk,np.zeros(len(mk))))
    T["a"]=a; T["b"]=b; return T,M
def dpnl(T,M,n,lim=None):
    w=T.k.to_numpy(float); P=X.bank(T,M,w,lim,n) if lim else M; C.T_R=np.array([m[0][-1] for m in P]); return np.diff(C.curve(T,P,n,w)[0])
if __name__=="__main__":
    b4,b8,split=C.load_local(); T0,M0,G=C.build(b4,b8); n=len(G); dv=lambda x:pd.Series(x,G).resample("1D").sum().std(); ref=dv(Q.live(T0,M0,n,T0.k.to_numpy(float))); S={}; 
    for h in(8,12,24):
        al=[]
        for s in("ST","STRUCT","TURTLE"): r=cell(b4,s,h); al+=r; S[(s,h)]=r
        S[("ALL",h)]=al
    chk=pd.DataFrame(S[("ST",8)],columns="coin side inn xo r e full lv h".split()); old=T0[T0.h==8]; j=chk.merge(old,on=["coin","inn"],suffixes=("","_o")); print(f"check: 8h ST trades {len(chk)} vs engine {len(old)}, matched {len(j)}, biggest R difference {(j.r-j.r_o).abs().max():.1e}")
    L,B,info={}, {}, {}
    for key,r in S.items(): T,M=assemble(r,b4,G); d=dpnl(T,M,n); L[key]=d; B[key]=dpnl(T,M,n,10*dv(d)/ref); info[key]=T
    base=("ST",8); order=[base]+[k for k in S if k!=base]; yrs=n/2190; cor=pd.DataFrame({k:pd.Series(L[k],G).resample("1D").sum() for k in order}).corr()
    for nm,E in(("NOW",L),("BANK HALF",B)):
        R=Q.judge({("LIVE" if k==base else k):E[k] for k in order},G,split,True); print(f"\n  {nm}: sized for a 25% worst fall")
        for k in order: o=R["LIVE" if k==base else k]; T=info[k]; print(f"   {k[0]:<7}{'daily' if k[1]==24 else str(k[1])+'h':<6}{len(T):5d} trades ({len(T)/yrs/52:4.1f}/wk) win {100*(T.r>0).mean():2.0f}% avg {T.r.mean():+.3f}R | bet {.5*o['s']:.2f}% {o['y']:+6.1f}%/yr halves {o['y1']:+6.1f} / {o['y2']:+6.1f} | beats 8h ST {100*o['p']:3.0f}% | corr {cor[base][k]:+.2f} {'CANDIDATE' if k!=base and o['ok'] else ''}")
    print("\n  8h ST + one other, equal volatility (info, bank half on both):")
    for k in order[1:]:
        if k==("ALL",8): continue
        c=B[base]+B[k]*dv(B[base])/dv(B[k]); o=Q.judge({"LIVE":B[base],"x":c},G,split,True)["x"]; print(f"   + {k[0]:<7}{'daily' if k[1]==24 else str(k[1])+'h':<6} {o['y']:+6.1f}%/yr halves {o['y1']:+6.1f} / {o['y2']:+6.1f}  beats 8h ST alone {100*o['p']:3.0f}%")
