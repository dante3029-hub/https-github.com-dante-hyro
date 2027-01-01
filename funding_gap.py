#!/usr/bin/env python3
"""
funding_gap.py -- PRE-REGISTERED 1 Jan 2027, before any Hyperliquid funding history was seen. Not a price bet: collect the funding gap between venues.

IDEA    Long holders pay short holders "funding". The same coin has a different rate on Hyperliquid and Bybit. Short where longs pay more, long the
        same amount where they pay less: price moves cancel, the gap is the income. WHO PAYS: crowded longs on one venue; the gap lasts because
        moving money between venues is slow. (BitMEX reports BTC averaged 7.17%/yr over Binance, 2023-26; their own marketing, so we check it.)
DATA    public, no keys: funding + daily candles from api.hyperliquid.xyz and api.bybit.com, from 1 Jul 2023. 8 coins fixed in advance.
RULE    at 00:00 UTC, gap = average of the last 7 full days' (Hyperliquid - Bybit) funding, per year.
        open   when the gap is beyond +10% (short Hyperliquid, long Bybit) or beyond -10% (the reverse)
        close  when it is back inside 3% or has changed sign.   Each pair 1/4 of the book, at most 4 open, widest gaps first.
COSTS   0.085% on each of the 4 orders (0.34% a round trip). Price gaps between the venues counted every day.
SIZE    shown per $1 of hedged position; the account line assumes 2x on each venue, money split half and half (so $1 of account = $1 hedged).
PASS    all of: monthly t > 3; profit in both halves (split 1 Apr 2025); profit over the last 12 months; >= 8% a year on the account;
        worst account fall under 5%; still profitable without its best 3 trades. One try, no retuning.
NOT IN THE TEST  one side can be liquidated in a fast move while the other wins (needs spare margin and moving money), a venue can fail or freeze
        withdrawals, and small real fills. These decide whether it is tradeable even after a PASS.
USAGE   python3 funding_gap.py           collect (resumes if stopped) and test; about 1-1.5 hours the first time
        python3 funding_gap.py --selftest   offline, fake data
"""
from __future__ import annotations
import json, logging, os, sys, time, urllib.error, urllib.parse, urllib.request
import numpy as np, pandas as pd
COINS=["BTC","ETH","SOL","XRP","DOGE","BNB","AVAX","LINK"]; START=pd.Timestamp("2023-07-01"); SPLIT=pd.Timestamp("2025-04-01"); FEE=.00085; OPEN,CLOSE,SLOTS=.10,.03,4
CACHE=os.path.expanduser("~/funding_gap"); HL="https://api.hyperliquid.xyz/info"; BY="https://api.bybit.com/v5/market/"; DAY=86_400_000; HOUR=3_600_000
log=logging.getLogger("gap")
def call(url,body=None,pause=0.3,tries=8):
    """one public request with polite pacing; waits and retries on rate limits and network errors, raises after `tries`"""
    for k in range(tries):
        try:
            rq=urllib.request.Request(url,data=None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json","User-Agent":"funding-gap-research"})
            with urllib.request.urlopen(rq,timeout=40) as r: out=json.load(r)
            time.sleep(pause)
            if isinstance(out,dict) and out.get("retCode",0)!=0: raise ValueError(f"Bybit says {out.get('retCode')}: {out.get('retMsg')}")
            return out
        except urllib.error.HTTPError as e: w=min(120,15*2**k) if e.code in (403,418,429) else 3*(k+1); log.warning("HTTP %s, waiting %ss",e.code,w); time.sleep(w)
        except (urllib.error.URLError,TimeoutError,ConnectionError,ValueError,OSError) as e: log.warning("%s, retrying",e); time.sleep(3*(k+1))
    raise RuntimeError(f"gave up on {url}")
def save(path,rows):
    tmp=path+".part"
    with open(tmp,"w") as f: json.dump(rows,f)
    os.replace(tmp,path)
def read(path):
    try:
        with open(path) as f: return json.load(f)
    except FileNotFoundError: return []
    except json.JSONDecodeError: log.warning("damaged cache %s, starting it again",path); return []
def hl_funding(c,end):
    p=f"{CACHE}/hl_{c}.json"; rows=read(p); t=rows[-1][0]+1 if rows else int(START.timestamp()*1000); n=0
    while t<end:
        js=call(HL,{"type":"fundingHistory","coin":c,"startTime":t,"endTime":end},pause=7.0)           # ~45 weight a call: leaves room for the wallet collector
        new=[[int(x["time"]),float(x["fundingRate"])] for x in js if int(x["time"])>=t]
        if not new: break
        rows+=new; t=new[-1][0]+1; n+=1
        if n%10==0: save(p,rows); print(f"  {c}: Hyperliquid funding up to {pd.Timestamp(t,unit='ms').date()}",flush=True)
    save(p,rows); return pd.Series({a:b for a,b in rows},dtype=float)
def by_funding(c,end):
    p=f"{CACHE}/by_{c}.json"; rows={a:b for a,b in read(p)}; lo=max(rows) if rows else int(START.timestamp()*1000); e=end
    while e>lo:
        js=call(BY+"funding/history?"+urllib.parse.urlencode(dict(category="linear",symbol=c+"USDT",startTime=lo,endTime=e,limit=200)))["result"]["list"]
        if not js: break
        for x in js: rows[int(x["fundingRateTimestamp"])]=float(x["fundingRate"])
        m=min(int(x["fundingRateTimestamp"]) for x in js)
        if m>=e or len(js)<200: break
        e=m-1
    save(p,sorted(rows.items())); return pd.Series(rows,dtype=float).sort_index()
def closes(c,end):
    a=call(HL,{"type":"candleSnapshot","req":{"coin":c,"interval":"1d","startTime":int(START.timestamp()*1000),"endTime":end}},pause=5.0); h=pd.Series({int(x["t"]):float(x["c"]) for x in a},dtype=float); b={}; e=end
    while e>int(START.timestamp()*1000):
        js=call(BY+"kline?"+urllib.parse.urlencode(dict(category="linear",symbol=c+"USDT",interval="D",end=e,limit=1000)))["result"]["list"]
        if not js: break
        b.update({int(x[0]):float(x[4]) for x in js}); m=min(int(x[0]) for x in js)
        if len(js)<1000: break
        e=m-1
    return h,pd.Series(b,dtype=float).sort_index()
def daily(s,per_day=None):
    """sum of payments in each UTC day; a payment stamped 00:00 belongs to the day just ended. Days with many missing payments become NaN"""
    ix=pd.to_datetime(s.index.to_numpy()-60_000*10,unit="ms").floor("D"); g=s.groupby(ix).agg(["sum","size"]); ok=g["size"]>=(per_day if per_day else g["size"].rolling(15,min_periods=1,center=True).median()*.99); return g["sum"].where(ok)
def collect():
    os.makedirs(CACHE,exist_ok=True); end=int(time.time()*1000)//DAY*DAY; o={k:{} for k in("fh","fb","ph","pb")}
    for c in COINS:
        print(f"{c} ...",flush=True); a,b=hl_funding(c,end),by_funding(c,end); h,y=closes(c,end); o["fh"][c],o["fb"][c]=daily(a,20),daily(b)
        for k,z in(("ph",h),("pb",y)): z.index=pd.to_datetime(z.index,unit="ms"); o[k][c]=z
    ix=pd.date_range(START,pd.Timestamp(end,unit="ms")-pd.Timedelta(days=1),freq="D"); return {k:pd.DataFrame(v).reindex(ix) for k,v in o.items()}
def test(d,quiet=False):
    fh,fb,ph,pb=(d[k] for k in("fh","fb","ph","pb")); C=list(fh.columns); gap=(fh-fb); sig=(gap.rolling(7,min_periods=6).mean()*365).to_numpy(); g=gap.to_numpy(); rh,rb=(x.pct_change(fill_method=None).to_numpy() for x in(ph,pb)); ix=fh.index; n=len(ix); pos={}; inc=np.zeros(n); px=np.zeros(n); fee=np.zeros(n); tr=[]; w=1/SLOTS
    for t in range(1,n):
        for c,p in pos.items():                                                         # money made today on what was held since last midnight
            a=p[0]*np.nan_to_num(g[t,c]); b=p[0]*np.nan_to_num(rb[t,c]-rh[t,c]); inc[t]+=w*a; px[t]+=w*b; p[1]+=a+b
        for c in list(pos):
            s=sig[t,c]
            if not np.isfinite(s) or s*pos[c][0]<CLOSE: p=pos.pop(c); fee[t]+=2*FEE*w; tr.append((C[c],ix[p[2]],ix[t],p[0],p[1]-4*FEE))
        for c in np.argsort(-np.nan_to_num(np.abs(sig[t]))):
            if len(pos)>=SLOTS or not np.isfinite(sig[t,c]) or abs(sig[t,c])<OPEN: break
            if c not in pos: pos[int(c)]=[int(np.sign(sig[t,c])),0.,t]; fee[t]+=2*FEE*w
    tr+=[(C[c],ix[p[2]],ix[-1],p[0],p[1]-2*FEE) for c,p in pos.items()]; x=pd.Series(inc+px-fee,ix); m=x.groupby(x.index.to_period("M")).sum(); T=pd.DataFrame(tr,columns="coin open close side r".split()); t_=m.mean()/(m.std()/len(m)**.5) if m.std()>0 else 0; yr=n/365; e=x.cumsum(); dd=(e-e.cummax()).min(); h=x.index<SPLIT; last=x.iloc[-365:].sum(); best=T.r.nlargest(3).sum()*w if len(T) else 0
    ok=t_>3 and x[h].sum()>0 and x[~h].sum()>0 and last>0 and x.sum()/yr>=.08 and dd>-.05 and x.sum()-best>0
    if not quiet:
        print(f"\n== FUNDING GAP, Hyperliquid against Bybit, {ix[0].date()} to {ix[-1].date()}, {len(C)} coins ==\n  average gap per year (Hyperliquid minus Bybit):",", ".join(f"{c} {100*365*gap[c].mean():+.1f}%" for c in C)); print("  by year:",{y:round(100*365*float(v),1) for y,v in gap.mean(axis=1).groupby(gap.index.year).mean().items()}); print("  days with both venues' data:",", ".join(f"{c} {int(gap[c].notna().sum())}" for c in C))
        if len(T): print(f"  {len(T)} trades, win {100*(T.r>0).mean():.0f}%, held {(T.close-T.open).dt.days.mean():.0f} days, avg {100*T.r.mean():+.2f}% | share short Hyperliquid {100*(T.side>0).mean():.0f}%")
        print(f"  ACCOUNT: {100*x.sum()/yr:+.1f}%/yr = funding {100*inc.sum()/yr:+.1f}, price gaps {100*px.sum()/yr:+.1f}, costs {-100*fee.sum()/yr:+.1f} | worst fall {100*dd:.1f}% | monthly t {t_:+.2f}, months up {100*(m>0).mean():.0f}% | halves {100*x[h].sum()/(h.sum()/365):+.1f} / {100*x[~h].sum()/((~h).sum()/365):+.1f}%/yr | last 12 months {100*last:+.1f}% | without best 3 trades {100*(x.sum()-best)/yr:+.1f}%/yr"); print("\n  PRE-REGISTERED VERDICT:","PASS" if ok else "REJECT")
    return ok
def fake(seed,edge):
    g=np.random.default_rng(seed); ix=pd.date_range(START,"2026-12-31"); k=lambda f:pd.DataFrame({c:f() for c in COINS},ix); n=len(ix)
    def ar(s,r=.9): e=g.normal(0,s,n); o=np.zeros(n); [o.__setitem__(i,r*o[i-1]+e[i]) for i in range(1,n)]; return o
    fb=k(lambda:.0003+ar(.0001)); fh=fb+k(lambda:edge/365+ar(.0001 if edge else .00006)); pb=k(lambda:100*np.exp(np.cumsum(g.normal(0,.03,n)))); ph=pb*(1+k(lambda:g.normal(0,.0003,n))); return dict(fh=fh,fb=fb,ph=ph,pb=pb)
if __name__=="__main__":
    logging.basicConfig(level=logging.WARNING,format="%(asctime)s %(message)s")
    if "--selftest" in sys.argv:
        print("no real gap, passing:",sum(test(fake(s,0.),True) for s in range(20)),"of 20 | a steady 15% a year gap, passing:",sum(test(fake(s,.15),True) for s in range(20)),"of 20"); s=pd.Series({int((START+pd.Timedelta(hours=8*i)).timestamp()*1000):1. for i in range(1,31)}); assert (daily(s)==3).all(),daily(s); d=fake(1,.15); test(d); sys.exit()
    try: test(collect())
    except KeyboardInterrupt: print("\nstopped; run it again and it carries on from here"); sys.exit(130)
    except RuntimeError as e: print(f"\nSTOPPED: {e}. Run it again later, it carries on from here"); sys.exit(1)
