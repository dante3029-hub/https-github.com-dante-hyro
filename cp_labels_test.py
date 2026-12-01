"""Re-run of the earlier pre-registered breakout tests with the CORRECTED labels (cp_labels.py).
Rules unchanged from cp_breaks.py / breaks_chand.py; only the signal port is fixed."""
import numpy as np, pandas as pd, zlib
import cp_labels as CL, cp_diamonds as CD, hist_breaks as HB
CD.signals = lambda d: CL.signals(*(d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")))
print("\n  A) Break Res long / Break Sup short, exit 10 days or opposite label (cp_breaks rules), top 30, 2023-26")
CD.run("1D", np.random.default_rng(zlib.crc32(b"cp_breaks")))
HB.signals = CL.signals
import breaks_chand as BC
print("\n  B) + trend 10/40 filter + 3xATR chandelier (breaks_chand rules)")
BC.main()
