"""oi_tamper.py -- future-tampering check on the OI rank sleeve: scramble every OI value from day K on.
Results on days <= K must not change at all (if they do, the sleeve reads the future)."""
import numpy as np, oos_book as OB
P = OB.build_panels(); PX, R, FN = P["PX"], P["R"], P["FN"]
run = lambda OI: OB.run_sleeve(OB.sig_oi(OI), PX, R, FN, 5, 3, 3, OB.STOP_PLATEAU, P["has_oi"])
base = run(P["OI"]); rg = np.random.default_rng(7); ok = True
for K in (300, 600, 900):
    OI2 = P["OI"].copy(); OI2[K:] = OI2[K:] * rg.uniform(0.2, 5.0, OI2[K:].shape)
    x = run(OI2); before = np.abs(x[:K + 1] - base[:K + 1]).max(); after = np.abs(x[K + 2:] - base[K + 2:]).max()
    print(f"  K={K}: max change on days <= K {before:.2e}   after K {after:.4f}"); ok &= before == 0 and after > 0
print("  FUTURE TAMPER: " + ("PASS (no lookahead)" if ok else "FAIL"))
