#!/usr/bin/env bash
# Runs every test waiting on 2019-23 data, one after another, and saves the results. Read-only: no keys, no orders.
set -u
cd "$(dirname "$0")"
BASE=https://raw.githubusercontent.com/dante3029-hub/https-github.com-dante-hyro/research/nov-2026
for f in dante_st_hist.py risk_cap.py exit_bank.py more_risk.py bank_8h.py agree_book.py star_hist.py star_pair.py take_profit.py; do curl -fsSL -o "$f.new" "$BASE/$f" && mv "$f.new" "$f" || { echo "download failed: $f"; exit 1; }; done
: > results.txt
run() { echo; echo "##### $1"; shift; "$@" 2>&1 | grep -v "bars$" | tail -n 40; }
{
  run "1. BANK HALF on 4h + 8h"  python3 exit_bank.py --hist --pick BANK
  run "2. BANK HALF on 8h alone" python3 bank_8h.py --hist
  run "3. STAR on its own"       python3 star_hist.py --hist
  run "4. 8h + STAR together"    python3 star_pair.py --hist
  run "5. SELL EVERYTHING AT +15%" python3 take_profit.py --hist
  echo; echo "ALL DONE"
} 2>&1 | tee results.txt
