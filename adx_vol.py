#!/usr/bin/env python3
"""adx_vol.py -- 12h Supertrend + structure flip with ADX(14)>25 AND volume>1.5x avg on the entry bar,
vs each alone and unfiltered, all on the same 25 coins (6 Dec 2026). Exits unchanged (E2).
Combined cell is one extra test after seeing ADX and VOL separately: bar t > 2.6, better than both
single filters in both halves, else it is not an improvement.  USAGE python3 -u adx_vol.py"""
import math, numpy as np, pandas as pd
import ms_lab as M, ms_exits as X, v29_test as V, flow_confirm as F, regime_filter as RF, setup_lab as S
_C = {}
def build(kind, o, h, l, c, v):
    p = X.build("E2", o, h, l, c, 10)
    if kind == "none": return p
    with np.errstate(invalid="ignore"):
        adx_ok = V.adx(h, l, c, 14) > 25
        vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy(); vol_ok = v > 1.5 * vavg
    ok = {"ADX": adx_ok, "VOL": vol_ok, "ADX+VOL": adx_ok & vol_ok, "ADX|VOL": adx_ok | vol_ok}[kind]
    return RF.gate(p, ok.astype(float))
def ev(bars, kind, rg):
    M.build = lambda k, h, l, c, n: build(kind, _C["o"], h, l, c, _C["v"])
    ss, cc, tr = [], [], 0
    for coin, d in bars.items():
        _C["o"], _C["v"] = d.open.to_numpy(float), d.volume.to_numpy(float)
        s, c, t = M.evaluate({coin: d}, "x", 10, rg); ss.append(s.rename(coin)); cc.append(c.rename(coin)); tr += t
    return pd.concat(ss, axis=1).mean(axis=1), pd.concat(cc, axis=1).mean(axis=1), tr
def main():
    rg = np.random.default_rng(25); sr = lambda y: y.mean() / y.std() * math.sqrt(365)
    bars = F.load12(); print(f"{len(bars)} coins, 12h, 2023-26\n"); res = {}
    for k in ("none", "ADX", "VOL", "ADX+VOL", "ADX|VOL"):
        res[k] = ev(bars, k, rg); M.report(k if k != "none" else "unfiltered", *res[k], tmin=2.6 if k == "ADX+VOL" else 99)
    mid = res["none"][0].index[len(res["none"][0]) // 2]
    def halves(s): return sr(s[s.index < mid]), sr(s[s.index >= mid])
    for k in ("ADX", "VOL", "ADX|VOL"):
        a = halves(res["ADX+VOL"][0]); b = halves(res[k][0])
        print(f"  ADX+VOL vs {k}: halves {a[0]-b[0]:+.2f} / {a[1]-b[1]:+.2f}")
    print("\n  null: random-walk prices, real volume")
    for seed in (1, 2):
        fake = S.fake_world(bars, seed)
        for coin in fake: fake[coin]["volume"] = bars[coin]["volume"].to_numpy()
        for k in ("none", "ADX+VOL"): M.report(f"fake{seed} {k}", *ev(fake, k, rg), tmin=99)
if __name__ == "__main__": main()
