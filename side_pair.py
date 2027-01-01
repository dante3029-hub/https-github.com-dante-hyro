#!/usr/bin/env python3
"""side_pair.py -- rules written 1 Jan 2027 before any result of these pairs. One SIMPLE second strategy next to the 8h Supertrend system.
MAIN   8h ST, shown with bank half (trigger 3.0%) and without it, because bank half still has to pass 2019-23.
SIDE   MOM   buy the 6 coins that rose most over 21 days, short the 6 that fell most; each day's picks held 7 days (passed before, both periods)
       CARRY long the 5 coins with the cheapest funding, short the 5 dearest, 7 days, funding paid and earned (passed before, both periods)
       BOTH  the two together, half size each        STAR  the daily star longs, sell when a tick drops (in-sample only)
SIZE   each side strategy gets the SAME volatility as the main one, from past data only (last 90 days). No other weights tried.
JUDGED sized to a 25% worst fall of the real account. Candidate for 2019-23: more growth than MAIN alone in both halves AND in >= 90% of 2,000
       paired quarter resamples. 4 side strategies tried. Costs 0.085% a side.
USAGE  python3 side_pair.py"""
import sys; sys.argv=sys.argv[:1]
import numpy as np, pandas as pd, risk_cap as C, exit_bank as X, more_risk as Q, star_bank as S
if __name__=="__main__":
    b4,b8,split=C.load_local(); T,M,G=C.build(b4,b8); n=len(G); w=np.where(T.h==8,T.k.to_numpy(float),0.); live=Q.live(T,M,n,w); P=X.bank(T,M,w,3.0,n); C.T_R=np.array([m[0][-1] for m in P]); bank=np.diff(C.curve(T,P,n,w)[0]); _,_,L=Q.versions(T,M,G,b4,Q.funding)
    s,c,v=S.signals(); E,_,_=S.run(s.clip(lower=0),c,v,"TICK"); e=E.diff().fillna(0); star=np.zeros(n); at=G.searchsorted(e.index+pd.Timedelta("20h")); ok=at<n; np.add.at(star,at[ok],100*e.to_numpy()[ok])
    for nm,m in (("WITH bank half",bank),("WITHOUT bank half",live)):
        mo,ca,st=(Q.sized(x,m) for x in (L["mom"],L["carry"],star)); D={"LIVE":m,"MOM":m+mo,"CARRY":m+ca,"BOTH":m+(mo+ca)/2,"STAR":m+st}; R=Q.judge(D,G,split,True); print(f"\n  8h Supertrend {nm}, sized for a 25% worst fall"); d=pd.DataFrame({"m":m,"MOM":mo,"CARRY":ca,"STAR":st},G).resample("1D").sum(); cor=d.corr()["m"]
        for k,o in R.items():
            a=pd.Series(Q.account(D[k]*o["s"]),G); y=a.resample("YE").last(); yr=(100*(y/y.shift(1).fillna(1)-1)).round(0).astype(int).tolist(); mm=a.resample("ME").last().pct_change().dropna(); print(f"   {'alone' if k=='LIVE' else '+ '+k:<8} 8h bet {.35*o['s']:.2f}%  {o['y']:+6.1f}%/yr halves {o['y1']:+6.1f} / {o['y2']:+6.1f} | beats alone {100*o['p']:3.0f}% | months up {100*(mm>0).mean():2.0f}% worst month {100*mm.min():5.1f}% | years {yr} {'' if k not in cor.index else f'corr {cor[k]:+.2f}'} {'CANDIDATE' if o['ok'] else ''}")
