#!/usr/bin/env python3
"""bank_8h.py -- PRE-REGISTERED 1 Jan 2027, before any 2019-23 result. Bank half on the 8h system ALONE, rules fixed from 2023-26:
when all open 8h trades together are up 8.5x one trade's risk (3.0% of the account at 0.35% a trade), sell half of each; checked on 4h closes.
SEEN on 2023-26 (in-sample): at a 25% worst real account fall, live 8h +18.1%/yr, with bank half +34.9%/yr, ahead in 95% of resamples.
PASS    on 2019-23, sized to the same 25% fall: ahead of live 8h in both halves AND in >= 95% of 2,000 paired quarter resamples (stricter than the
        90% for 4h + 8h, because this is a second try at the same idea). One try, no retuning. Everything else shown is information only.
USAGE   python3 bank_8h.py --hist   (needs exit_bank.py, risk_cap.py, more_risk.py, dante_st_hist.py beside it) | no flag = 2023-26"""
import sys, numpy as np, more_risk as Q, risk_cap as C, exit_bank as X
TRIG=3.0
def run(T,M,G,split,hist):
    n=len(G); w0=T.k.to_numpy(float); ok=None
    def bank(w,lim): P=X.bank(T,M,w,lim,n); C.T_R=np.array([m[0][-1] for m in P]); return np.diff(C.curve(T,P,n,w)[0])
    for nm,q,lim,b in (("8h only",T.h==8,TRIG,.35),("4h only (info)",T.h==4,7.6,.5),("4h + 8h (info)",T.h>0,10.,.5)):
        w=np.where(q,w0,0.); o=Q.judge({"LIVE":Q.live(T,M,n,w),"BANK":bank(w,lim)},G,split,True); print(f"  {nm}: {q.sum()} trades, avg {T.r[q].mean():+.3f}R")
        for v,R in o.items(): print(f"     {v:<5} bet {b*R['s']:.2f}% a trade for a 25% worst fall -> {R['y']:+6.1f}%/yr  halves {R['y1']:+.1f} / {R['y2']:+.1f}  beats LIVE in {100*R['p']:.0f}%")
        if nm=="8h only": L,R=o["LIVE"],o["BANK"]; ok=R["y1"]>L["y1"] and R["y2"]>L["y2"] and R["p"]>=.95
    print(f"\n  {'PRE-REGISTERED VERDICT, bank half on 8h alone' if hist else 'in-sample'}: {'PASS' if ok else 'REJECT'}")
if __name__=="__main__":
    H="--hist" in sys.argv; b4,b8,split=(C.load_hist if H else C.load_local)(); T,M,G=C.build(b4,b8); print(f"\n== BANK HALF BY TIMEFRAME, {'2019-23' if H else '2023-26'}: {len(b4)} coins =="); run(T,M,G,split,H)
