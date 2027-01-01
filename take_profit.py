#!/usr/bin/env python3
"""take_profit.py -- PRE-REGISTERED 1 Jan 2027, before any 2019-23 result. Sell the whole trade at a fixed price move, live 4h + 8h signals and stops.
RULE    limit at +15% from entry, filled if a 4h candle trades through it; on the candle the trade would have exited anyway, assume the exit came
        first. Otherwise the live exit. 0.085% a side, +0.10% on stops.
SEEN    2023-26, 8 levels tried after looking at how far trades run: at a 25% worst real account fall, live +16.1%/yr, 3% +4.3%, 5% +6.8%, 8% +13.9%,
        10% +22.6%, 15% +40.3% (93% of resamples), 20% +40.2% (97%), 30% +26.7%, 50% +24.3%. 15% picked: most growth, ahead in both halves.
PASS    2019-23, sized to a 25% fall: 15% beats live in both halves AND in >= 95% of 2,000 paired quarter resamples (third exit idea on this data).
        One try, no retuning; the other levels are information only.
USAGE   python3 take_profit.py --hist | no flag = 2023-26     (needs more_risk, exit_bank, risk_cap, dante_st_hist)"""
import sys, numpy as np, more_risk as Q, risk_cap as C
LEVELS=(.03,.05,.08,.10,.15,.20,.30,.50); PICK=.15
def main(H):
    b4,b8,split=(C.load_hist if H else C.load_local)(); T,M,G=C.build(b4,b8); n=len(G); w=T.k.to_numpy(float); pct=(T.full/T.e).to_numpy(); best=[]
    for a in T.itertuples():
        d=b4[a.coin].reindex(G[a.a:a.b]); x=a.side*((d.high if a.side>0 else d.low).to_numpy()-a.e)/a.e; x=np.nan_to_num(x,nan=-9.).copy(); x[-max(1,a.h//4):]=-9.; best.append(x)
    D={}; S={}
    for L in (None,)+LEVELS:
        P=M
        if L is not None:
            P=[]
            for i,(m,x) in enumerate(zip(M,best)):
                z=np.flatnonzero(x>=L)
                if len(z): v=m[0].copy(); v[z[0]:]=(L-2*C.FEE)/pct[i]; P.append((v,v,m[2]))
                else: P.append(m)
        C.T_R=np.array([m[0][-1] for m in P]); k="LIVE" if L is None else f"{100*L:.0f}%"; D[k]=np.diff(C.curve(T,P,n,w)[0]); S[k]=C.T_R
    R=Q.judge(D,G,split,True); print(f"\n== TAKE EVERYTHING AT A FIXED PROFIT, {'2019-23, never seen' if H else '2023-26'}: {len(b4)} coins, {len(T)} trades, sized for a 25% worst fall ==")
    for k,o in R.items(): r=S[k]; print(f"  {'now' if k=='LIVE' else 'sell at +'+k:<14} win {100*(r>0).mean():2.0f}%  avg {100*(r*pct).mean():+.2f}% ({r.mean():+.3f}R)  {o['y']:+6.1f}%/yr  halves {o['y1']:+6.1f} / {o['y2']:+6.1f}  beats now in {100*o['p']:3.0f}%{'   <- the one being judged' if k=='15%' else ''}")
    o,L=R["15%"],R["LIVE"]; print(f"\n  {'PRE-REGISTERED VERDICT, sell at +15%' if H else 'in-sample'}: {'PASS' if o['y1']>L['y1'] and o['y2']>L['y2'] and o['p']>=.95 else 'REJECT'}")
if __name__=="__main__": main("--hist" in sys.argv)
