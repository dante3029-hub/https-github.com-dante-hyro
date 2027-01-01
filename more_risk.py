#!/usr/bin/env python3
"""more_risk.py -- PRE-REGISTERED 1 Jan 2027, before any result. Dante: "risk more without taking bigger hits; a 24/7 bot doesn't need every trade".
WHY     the big falls come from ~30 trades in the same direction turning together, so they are ONE bet. Work on the whole account, not the trade.
BOOK    live 4h + 8h signals, stops, exits. Everything below changes only what the ACCOUNT holds. 0.085% a side on every change.
 HEDGE50 / HEDGE100  once a day offset 50% / 100% of the book's market exposure (each position x its 60-day beta) with one ETH position
 VOLT     once a day resize all open trades so the book's expected volatility (last 30 days' covariances) sits at its own past median (x0.25 to x1.5)
 BEST10   at most 10 trades open; when signals compete, take the coins strongest (longs) / weakest (shorts) by 21-day return
 BANK     bank half (exit_bank.py), for reference: already waiting for its own 2019-23 test
 MOM      live + the verified momentum leg (21-day, top 6 / bottom 6, 7-day slices), sized to the live book's past volatility
 MOMCAR   live + momentum + the verified funding-carry leg (5 / 5, 7-day slices), each sized the same way
 MOMCARBANK  MOMCAR with bank half on the live part
JUDGED  each version is sized so the REAL account (compounding, open trades counted) falls 25% at worst, then yearly growth compared.
        2023-26: pick at most ONE, most growth, ahead of LIVE in both halves and in >= 90% of 2,000 paired quarter resamples.
        2019-23: same three conditions. One try, no retuning.
USAGE   python3 more_risk.py | --selftest (planted: an independent profitable leg and a pure market crash must be found; zero-profit legs must not)"""
import os, sys, numpy as np, pandas as pd, risk_cap as C, exit_bank as X
FEE=C.FEE; VERS=["LIVE","HEDGE50","HEDGE100","VOLT","BEST10","BANK","MOM","MOMCAR","MOMCARBANK"]
def account(d): return np.cumprod(np.maximum(1+d/100,1e-9))
def fall(d): a=np.r_[1,account(d)]; return (a/np.maximum.accumulate(a)-1).min()
def size_to(d,target=-.25):
    lo,hi=0,40.
    for _ in range(45): m=(lo+hi)/2; lo,hi=(m,hi) if fall(d*m)>target else (lo,m)
    return lo
def live(T,M,n,w,bank=False):
    P=X.bank(T,M,w,10,n) if bank else M; C.T_R=np.array([m[0][-1] for m in P]); E,_=C.curve(T,P,n,w); return np.diff(E)
def exposure(T,w,px,cols):
    """% of the account held in each coin during each candle (+ long, - short), from the price at the start of the candle"""
    X_=np.zeros(px.shape); ix={c:j for j,c in enumerate(cols)}
    for i in np.flatnonzero(w): j=ix[T.coin.iat[i]]; a,b=T.a.iat[i],T.b.iat[i]; X_[a:b,j]+=T.side.iat[i]*w[i]/(T.full.iat[i]/T.e.iat[i])*np.r_[1.,px[a:b-1,j]/T.e.iat[i]]
    return np.nan_to_num(X_)
def hedge(d,X_,R,eth,frac):
    n=len(d); RR=pd.DataFrame(R); m=RR[eth]; B=(RR.rolling(360,min_periods=120).cov(m)).div(m.rolling(360,min_periods=120).var(),axis=0).shift(1).clip(0,3).fillna(1).to_numpy(); h=-frac*(X_*B).sum(1); day=np.arange(n)//6*6; h=h[day]; return d+h*np.nan_to_num(R[:,eth])-np.abs(np.diff(np.r_[0,h]))*FEE
def volt(d,X_,R):
    n=len(d); s=np.ones(n); hist=[]; cur=1.; R0=np.nan_to_num(R)
    for t in range(0,n,6):
        if t>=180:
            x=X_[t]; v=(R0[t-180:t]@x).std()
            if v>1e-9:
                if len(hist)>=60: cur=float(np.clip(np.median(hist)/v,.25,1.5))
                hist.append(v)
        s[t:t+6]=cur
    return d*s-np.abs(np.diff(np.r_[1,s]))*np.abs(X_).sum(1)*FEE
def best(T,M,mom,K=10):
    w=T.k.to_numpy(float); out=np.zeros(len(T)); op=[]; A,B=T.a.to_numpy(),T.b.to_numpy(); q=np.nan_to_num(np.array([s*mom[max(a-1,0)].get(c,0) for s,a,c in zip(T.side,A,T.coin)]),nan=-9)
    for a in np.unique(A):
        op=[i for i in op if B[i]>a]; g=np.flatnonzero(A==a); g=g[np.argsort(-q[g],kind="stable")][:max(0,K-len(op))]; out[g]=w[g]; op+=list(g)
    return out
def leg(score,Rd,R4,day,K,hold=7,fund=None):
    """daily rank book on the 4h grid, % of the account at 0.5 gross a side. score row d uses closes up to the end of day d; held from day d+1"""
    s=score.to_numpy(); S=np.zeros(s.shape)
    for d in range(len(s)):
        ok=np.flatnonzero(np.isfinite(s[d]))
        if len(ok)>=2*K: o=ok[np.argsort(s[d,ok],kind="stable")]; S[d,o[-K:]]=.5/K; S[d,o[:K]]=-.5/K
    W=pd.DataFrame(S).rolling(hold,min_periods=1).sum().to_numpy()/hold; W=np.r_[np.zeros((1,W.shape[1])),W[:-1]]; n=len(day); w=W[day]; x=(w*np.nan_to_num(R4)).sum(1)*100; first=np.r_[True,day[1:]!=day[:-1]]; c=np.abs(np.diff(np.r_[np.zeros((1,W.shape[1])),W],axis=0)).sum(1)*FEE*100; x[first]-=c[day[first]]
    if fund is not None: x-=(w*np.nan_to_num(fund.to_numpy())[day]).sum(1)*100/6
    return x
def sized(x,ref):
    """scale a leg by past data only: live book's volatility so far / the leg's last 90 days"""
    a=pd.Series(ref).expanding(540).std().shift(1); b=pd.Series(x).rolling(540,min_periods=540).std().shift(1); k=(a/b).clip(upper=200).fillna(0).to_numpy(); return x*k[np.arange(len(x))//6*6]
def funding(days,cols):
    o={}
    for c in cols:
        p=f"funding_data/{c}_funding.csv"
        if os.path.exists(p): f=pd.read_csv(p); f.index=pd.to_datetime(f.ts,unit="ms"); o[c]=pd.to_numeric(f.rate,errors="coerce").resample("1D").sum(min_count=1).reindex(days)
    return pd.DataFrame(o,index=days).reindex(columns=cols)
def versions(T,M,G,b4,fund):
    n=len(G); cols=sorted(b4); px=pd.DataFrame({c:b4[c].close for c in cols}).reindex(G[:]); R=px.ffill(limit=6).pct_change(fill_method=None).clip(-.9,3).to_numpy(); px=px.ffill().to_numpy(); w=T.k.to_numpy(float); d=live(T,M,n,w); X_=exposure(T,w,px,cols); eth=cols.index("ETH"); D={"LIVE":d,"HEDGE50":hedge(d,X_,R,eth,.5),"HEDGE100":hedge(d,X_,R,eth,1.),"VOLT":volt(d,X_,R)}
    m21=pd.DataFrame(px,columns=cols).pct_change(126,fill_method=None); rk=m21.rank(axis=1,pct=True).to_dict("records"); rk=[{c:v-.5 for c,v in r.items() if v==v} for r in rk]; D["BEST10"]=live(T,M,n,best(T,M,rk)); D["BANK"]=live(T,M,n,w,True)
    days=pd.DatetimeIndex(sorted(set(G.floor("D")))); day=days.get_indexer(G.floor("D")); raw=pd.DataFrame(pd.DataFrame({c:b4[c].close for c in cols}).reindex(G).to_numpy(),G,cols); cd=raw.resample("1D").last().reindex(days); F=fund(days,cols)
    mo=leg(cd/cd.shift(21)-1,None,R,day,6,fund=F); ca=leg(-F.rolling(7,min_periods=7).mean().where(cd.notna()),None,R,day,5,fund=F); ms,cs=sized(mo,d),sized(ca,d); D["MOM"]=d+ms; D["MOMCAR"]=d+ms+cs; D["MOMCARBANK"]=D["BANK"]+ms+cs; return D,X_,dict(mom=mo,carry=ca,mom_sized=ms,carry_sized=cs)
def judge(D,G,split,quiet=False):
    h=G.searchsorted(split); n=len(G); qs=np.unique((G-pd.Timedelta(hours=1)).to_period("Q"),return_inverse=True)[1]; K=qs.max()+1; rg=np.random.default_rng(1); pick=rg.integers(0,K,(2000,K)); out={}
    for v,d in D.items():
        s=size_to(d); gr=lambda x:100*(account(x)[-1]**(2190/len(x))-1); B=[d[qs==q] for q in range(K)]; z=[]
        for p in pick: x=np.cumsum(np.concatenate([B[q] for q in p])); z.append(x[-1]/-(x-np.maximum.accumulate(np.r_[0,x])[1:]).min())
        R=out[v]=dict(s=s,y=gr(d*s),y1=gr(d[:h]*s),y2=gr(d[h:]*s),z=np.array(z)); L=out.get("LIVE",R); R["p"]=(R["z"]>L["z"]).mean(); R["ok"]=v!="LIVE" and R["y1"]>L["y1"] and R["y2"]>L["y2"] and R["p"]>=.9
        if not quiet: dd=pd.Series(d,G); print(f"  {v:<11} at today's size: {gr(d):+6.1f}%/yr, account falls {100*fall(d):5.1f}% | sized for a 25% fall: bet x{s:.2f} ({.5*s:.2f}% on 4h) -> {R['y']:+6.1f}%/yr  halves {R['y1']:+6.1f} / {R['y2']:+6.1f}  beats LIVE in {100*R['p']:3.0f}%  {'ok' if R['ok'] else ''}",flush=True)
    return out
def selftest():
    G=pd.date_range("2023-02-01",periods=8000,freq="4h"); bad=good=crash=0
    for s in range(12):
        g=np.random.default_rng(s); d=g.normal(.02,.45,8000); z=judge({"LIVE":d,"zero":d+sized(g.normal(0,1,8000),d),"real":d+sized(g.normal(.06,1,8000),d)},G,G[4000],True); bad+=z["zero"]["ok"]; good+=z["real"]["ok"]
        m=g.normal(0,.01,8000); m[g.choice(8000,25)]=-.12; X_=np.full((8000,2),[100.,0.]); R=np.c_[m+g.normal(0,.002,8000),m]; d=(X_*R).sum(1)+g.normal(.12,.1,8000); crash+=judge({"LIVE":d,"H":hedge(d,X_,R,1,1.)},G,G[4000],True)["H"]["ok"]
    print(f"zero-profit leg accepted {bad}/12 (want ~0) | real independent leg accepted {good}/12 | hedge removes planted market crashes {crash}/12")
if __name__=="__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    b4,b8,split=C.load_local(); T,M,G=C.build(b4,b8); D,X_,L=versions(T,M,G,b4,funding); print(f"\n== RISK MORE WITHOUT BIGGER HITS, 2023-26: {len(b4)} coins, {len(T)} trades =="); R=judge(D,G,split); ok=[v for v in VERS if R[v]["ok"]]; print("\n  PICK to take to 2019-23:",max(ok,key=lambda v:R[v]["y"]) if ok else None)
    dl=pd.DataFrame({"live":D["LIVE"],"momentum":L["mom"],"carry":L["carry"]},G).resample("1D").sum(); print("\n  daily correlation with live: momentum %.2f, carry %.2f | own Sharpe: live %.2f momentum %.2f carry %.2f"%(dl.corr().live.momentum,dl.corr().live.carry,*[dl[c].mean()/dl[c].std()*365**.5 for c in dl]))
