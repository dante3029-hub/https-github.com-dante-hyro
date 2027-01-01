#!/usr/bin/env python3
"""star_hist.py -- PRE-REGISTERED 1 Jan 2027, before any 2019-23 result of this version. Dante's daily star signal, LONGS ONLY, as a second strategy.
RULES   buy at the daily close when all four first line up: trend 10/40 long, Supertrend(10,3)+structure long, Turtle S2 long, and the coin is in the
        top 6 by 21-day return. Size 1/(20-day volatility), fixed at entry. Sell at the close when ANY of the four drops. No stop. 0.085% a side.
CONTROL each trade is matched with 50 random coins trading that day: same dates, same sizing rule, same costs.
PASS    (1) excess over the control, averaged by entry month: t > 2.0; (2) excess > 0 in both halves (split Jul 2021); (3) the book itself makes
        money in both halves. One try, no retuning. Info only: the 7-day exit, and simply holding all coins.
KNOWN   the long+short 7-day version passed 2019-23 (row 119), so this is a related, not a fully independent, check. Funding not charged.
USAGE   python3 star_hist.py --hist      (needs agree_book.py beside it; daily prices cached in ~/binance_hist_1d)
        python3 star_hist.py             (2023-26, where the idea was seen) | --selftest (random-walk prices: must not pass)"""
import sys, numpy as np, pandas as pd, agree_book as A
HIST="--hist" in sys.argv; MID=pd.Timestamp("2021-07-01" if HIST else "2025-01-05"); FEE=.00085
def prep(data):
    idx=pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in data.values()]))); N=list(data)
    F=lambda k: pd.DataFrame({c:data[c][k] for c in N}).reindex(idx); H,L,C=F("high"),F("low"),F("close"); per=lambda f: pd.DataFrame({k:f(H[k].to_numpy(),L[k].to_numpy(),C[k].to_numpy()) for k in N},index=idx)
    t=np.sign(C.rolling(10).mean()-C.rolling(40).mean()); st,ms,tu=per(A.supertrend_dir),per(A.structure),per(A.turtle); mom=C/C.shift(21)-1; ok=(mom.notna().sum(axis=1)>=12).to_numpy()[:,None]
    return ((t==1)&(st==1)&(ms==1)&(tu==1)&mom.rank(axis=1,ascending=False).le(6)&ok).to_numpy(),C,C.pct_change(fill_method=None).rolling(20).std().to_numpy()
def trades(S,C,V,exit_):
    """(entry day, exit day, coin, size, return on size after costs). A coin that stops trading is sold at its last price."""
    c=C.to_numpy(); last=C.ffill().to_numpy(); T,n=c.shape; out=[]
    for j in range(n):
        t=1
        while t<T-1:
            if S[t,j] and not S[t-1,j] and np.isfinite(c[t,j]) and V[t,j]>0:
                u=t+1
                while u<T-1 and np.isfinite(c[u,j]) and (S[u,j] if exit_=="TICK" else u-t<7): u+=1
                out.append((t,u,j,min(.02/V[t,j],2),last[u,j]/c[t,j]-1-2*FEE)); t=u if exit_=="TICK" else u+1
            else: t+=1
    return pd.DataFrame(out,columns="a b j q r".split()).sort_values("a").reset_index(drop=True),last
def test(data,nm,quiet=False):
    S,C,V=prep(data); c=C.to_numpy(); rg=np.random.default_rng(3); ok=False
    for ex in ("TICK","7D"):
        D,last=trades(S,C,V,ex)
        if len(D)<30: print("too few trades"); return False
        ctl=[]
        for x in D.itertuples():
            k=np.flatnonzero(np.isfinite(c[x.a])&(V[x.a]>0)); k=rg.choice(k,50); ctl.append((np.minimum(.02/V[x.a,k],2)*(last[x.b,k]/c[x.a,k]-1-2*FEE)).mean())
        D["y"]=D.q*D.r; D["x"]=D.y-np.array(ctl); day=C.index[D.a]; m=D.groupby(day.to_period("M")).x.mean(); t=m.mean()/(m.std()/len(m)**.5); h=day<MID; E=np.zeros(len(C))
        for x in D.itertuples(): E[x.a+1:x.b]+=x.q*(last[x.a+1:x.b,x.j]/c[x.a,x.j]-1-2*FEE); E[x.b:]+=x.y
        e=pd.Series(E,C.index); d=e.diff().fillna(0); k=.15/(d[70:].std()*365**.5); dd=(e-e.cummax()).min(); yr=len(e[70:])/365; a,b=D.x[h].mean(),D.x[~h].mean(); p1,p2=e[C.index<MID].iloc[-1],e.iloc[-1]-e[C.index<MID].iloc[-1]
        win=t>2 and a>0 and b>0 and p1>0 and p2>0; ok=win if ex=="TICK" else ok
        if not quiet:
            print(f"  {'MAIN: sell when a tick drops' if ex=='TICK' else 'info: sell after 7 days     '} {len(D)} trades, win {100*(D.r>0).mean():.0f}%, avg {100*D.r.mean():+.2f}% middle {100*D.r.median():+.2f}% | vs random coins t {t:+.2f}, halves {100*a:+.2f}/{100*b:+.2f} | sized to 15% yearly volatility: {100*k*E[-1]/yr:+.1f}%/yr, worst drop {100*k*dd:.1f}%, halves made {100*k*p1:+.1f}%/{100*k*p2:+.1f}%")
            if ex=="TICK": g=(e.groupby(e.index.year).last().diff().fillna(e.groupby(e.index.year).last())*k*100).round(1); print("     by year:",g.to_dict())
    if not quiet:
        b=C.pct_change(fill_method=None).clip(-.9,3).mean(axis=1)[70:]; print(f"  info: hold every coin at the same risk {b.mean()*36500*.15/(b.std()*365**.5):+.1f}%/yr"); print(f"\n  {'PRE-REGISTERED VERDICT' if HIST else nm}: {'PASS' if ok else 'REJECT'}")
    return ok
def fake(seed,drift=False):
    g=np.random.default_rng(seed); ix=pd.date_range("2019-09-08","2023-01-31"); o={}; mk=g.normal(0,.03,len(ix))
    for i in range(50):
        z=g.normal(0,.045,len(ix))
        if drift: z+=np.repeat(g.choice([-.012,0,.012],len(ix)//40+1),40)[:len(ix)]                     # planted: coins trend for 40 days at a time
        c=np.exp(np.cumsum(mk+z)); w=np.abs(g.normal(0,.02,(2,len(ix)))); p=np.r_[1,c[:-1]]; o[f"C{i}"]=pd.DataFrame(dict(high=np.maximum(c,p)*(1+w[0]),low=np.minimum(c,p)*(1-w[1]),close=c),ix)
    return o
if __name__=="__main__":
    if "--selftest" in sys.argv: MID=pd.Timestamp("2021-07-01"); print("random walks passing:",sum(test(fake(s),"",True) for s in range(30)),"of 30 | planted trends passing:",sum(test(fake(s,True),"",True) for s in range(8)),"of 8"); sys.exit()
    D=A.load(); D={k:v for k,v in D.items() if not (k.startswith("1000") and k[4:] in D)}; print(f"\n== STAR longs, {'2019-23, this version never seen' if HIST else '2023-26, in-sample'}: {len(D)} coins =="); test(D,"in-sample")
