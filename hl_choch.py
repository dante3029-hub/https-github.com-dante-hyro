#!/usr/bin/env python3
"""
hl_choch.py -- Dante's pure structure trade (6 Dec 2026): enter on a HL, exit on a CHoCH.

Rules fixed before the run (Leviathan port from ms_lab, close-based BOS):
  long    structure is bullish (last BOS up) and a HL pivot is CONFIRMED (swing bars after the
          low) -> long at that close. Exit on the CHoCH: the first bearish BOS (close below the
          last swing low -- which is that HL or a later higher low).
  short   mirror: bearish structure + confirmed LH -> short; exit on the first bullish BOS.
  one position per coin; flat between exit and the next qualifying HL/LH.
Cells: daily / 12h / 4h x swing 5 / 10 / 20 = 9 cells, bar t > 2.5 (9 cells), both excess halves > 0.
Book, control (circular shift), null as ms_lab.
USAGE  python3 -u hl_choch.py
"""
import numpy as np
import ms_lab as M, setup_lab as S


def build(kind, h, l, c, n):
    sdir, hl_ev, lh_ev = M.leviathan(h, l, c, n)
    pos = np.full(len(c), np.nan); cur = 0.0
    for t in range(len(c)):
        if not np.isfinite(sdir[t]):
            continue
        if cur != 0 and sdir[t] != cur:
            cur = 0.0                                   # CHoCH: structure flipped against us
        if cur == 0:
            if sdir[t] > 0 and hl_ev[t]:
                cur = 1.0
            elif sdir[t] < 0 and lh_ev[t]:
                cur = -1.0
        pos[t] = cur
    return pos


def main():
    rg = np.random.default_rng(55)
    M.build = build
    for tf in ("1d", "12h", "4h"):
        bars = M.load(tf)
        print(f"\n== {tf}, enter on HL / LH, exit on CHoCH ==")
        for n in (5, 10, 20):
            M.report(f"swing {n}", *M.evaluate(bars, "HLCH", n, rg), tmin=2.5)
        if tf == "12h":
            for seed in (1, 2):
                M.report(f"fake{seed} swing 10", *M.evaluate(S.fake_world(bars, seed), "HLCH", 10, rg), tmin=2.5)


if __name__ == "__main__":
    main()
