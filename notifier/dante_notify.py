#!/usr/bin/env python3
"""
dante_notify.py — Discord alerts for the Dante Book (Dec 2026).

WHAT IT SENDS (only what passed testing, with the tested rules)
  Every 4h close  Dante system on 4h and 8h (8h closes at 00/08/16 UTC): BUY / SELL (enter at the next open,
                  with stop and position size), EXIT (Supertrend flipped: close at the next open), STOPPED.
                  Both use the verified exit (no take-profit, exit on the Supertrend flip).
                  Optional 12h (TIMEFRAMES=4h,8h,12h): it uses the original exit, so it also sends TP1 (half off).
  Daily (00 UTC)  Trend 10/40, Supertrend+structure and Turtle S2 changes per coin (BUY / SELL / EXIT),
                  and the "everything agrees" list: momentum top 6 (21-day) + trend leg long. ★ = all 3 long.
                  The daily message is always sent, so you know the notifier is alive.

RULES ARE COPIED FROM THE BACKTESTS (dante_st_hist.py, agree_book.py), not re-invented:
  entry = Supertrend(10,3) flip on a closed candle + daily Supertrend(10,3) of the last completed day agrees +
  flip-candle volume > 1.5x the 20-candle average; enter next open; stop 0.25 ATR(10) beyond the line, trails,
  only tightens; one trade per coin per timeframe; no new trade on the candle a trade exits (as backtested).

DATA  Bybit public market data (no API key). Universe: the top N by 24h turnover (default 60) among the crypto
      crypto perps by 24h turnover (Bybit symbolType; stocks, ETFs, commodities, forex skipped; listed < MIN_AGE_DAYS skipped).
SAFETY  Read-only: it never places orders and needs no exchange keys. The Discord webhook URL is read from the
        environment or a .env file next to this script (chmod 600); it is never printed or logged.

SETUP (server)
  mkdir -p ~/dante_notify && cd ~/dante_notify       # put this file here
  printf 'DISCORD_WEBHOOK_URL=<paste a NEW webhook URL here, on the server only>\\n' > .env && chmod 600 .env
  python3 dante_notify.py --dry-run                   # prints the messages instead of sending
  python3 dante_notify.py --test-webhook              # sends one test message
  crontab -e   ->   2 */4 * * * cd $HOME/dante_notify && /usr/bin/python3 dante_notify.py >> cron.log 2>&1
OPTIONS  --dry-run  --test-webhook  --force (resend the latest candle)
         --why BTC,AAVE (read-only: each recent Supertrend flip and whether it was alerted, and if not, why)
         --local DIR --now "2026-09-20 08:00" (testing on taker_data 1h CSVs)
ENV      TIMEFRAMES=4h,8h  TOP_N=60  MIN_AGE_DAYS=60  DAILY_ALL=0 (daily book on tested coins; 1 = all crypto)  RISK_4H=0.5  RISK_8H=0.35  RISK_12H=0.25 (risk per trade, % of account)  COINS=ETH,SOL,... (override)
"""
from __future__ import annotations

import fcntl
import json
import logging
import logging.handlers
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)     # nanmean of all-NaN early rows is expected

HERE = Path(__file__).resolve().parent
STATE_FILE = HERE / "state.json"
LOCK_FILE = HERE / ".lock"
BYBIT = "https://api.bybit.com"
STABLES = {"USDC", "USDE", "FDUSD", "DAI", "TUSD", "BUSD", "USDD", "PYUSD", "USD1", "RLUSD", "EUR", "XAUT", "PAXG"}
DISCORD_LIMIT = 1900          # Discord's hard limit is 2000 characters per message

log = logging.getLogger("dante_notify")


# ============================================================================ config
def load_env() -> None:
    """Read KEY=VALUE lines from .env next to the script. The .env file WINS over environment variables, so an
    old DISCORD_WEBHOOK_URL exported for another bot on the same server can't be picked up by mistake."""
    p = HERE / ".env"
    if not p.exists():
        return
    try:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")
    except OSError as e:
        log.error("could not read .env: %s", e)


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        log.warning("%s is not a number, using %s", name, default)
        return default


# ============================================================================ http
def http_json(url: str, tries: int = 4, timeout: int = 20) -> dict | None:
    """GET JSON with retries and backoff. Returns None after the last failure (caller decides)."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dante-notify/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            wait = 5 * (k + 1) if e.code in (403, 429) else 2 * (k + 1)
            log.warning("HTTP %s on %s (try %d), waiting %ss", e.code, url.split("?")[0], k + 1, wait)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            log.warning("network error on %s: %s (try %d)", url.split("?")[0], e, k + 1)
            time.sleep(2 * (k + 1))
    return None


# ============================================================================ market data
INTERVAL = {"4h": "240", "12h": "720", "1D": "D"}
TF_DELTA = {"4h": pd.Timedelta("4h"), "8h": pd.Timedelta("8h"), "12h": pd.Timedelta("12h"), "1D": pd.Timedelta("1D")}


RATE_LIMIT_CODES = {10006, 10018}       # Bybit "too many visits" / IP rate limit
MIN_GAP = 0.25                          # seconds between Bybit requests (~4/s): leaves room for the trading bot
_last_call = [0.0]


def bybit_get(path: str, tries: int = 6) -> dict | None:
    """Bybit public GET, throttled, retrying rate-limit answers with growing waits. None if it keeps failing."""
    for k in range(tries):
        wait = MIN_GAP - (time.monotonic() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()
        js = http_json(f"{BYBIT}{path}")
        if js is None:
            return None
        if js.get("retCode") in RATE_LIMIT_CODES:
            pause = 3.0 * (k + 1)
            log.info("Bybit rate limit, pausing %.0fs (try %d)", pause, k + 1)
            time.sleep(pause)
            continue
        return js
    log.warning("Bybit still rate-limiting after %d tries: %s", tries, path.split("?")[0])
    return None


# Which perps get alerts (changed 22 Dec 2026): every CRYPTO USDT perp on Bybit, ranked by 24h turnover. Bybit's
# instruments-info marks TradFi with symbolType ("stock", "commodity", "forex", "etf", ...); only "" (normal crypto)
# and "innovation" (innovation-zone crypto) pass, so any new TradFi type Bybit adds is blocked by default.
# Coins listed fewer than MIN_AGE_DAYS ago are skipped (the daily filter needs history). TESTED is kept only to
# label alerts for coins that were not in our backtest data.
CRYPTO_TYPES = {"", "innovation"}
TESTED = set("""1INCH AAVE ADA AIXBT ALGO ALPHA APT ARB ASTER ATOM AVAX AXS BAT BCH BNB BONK BTC CHZ COMP CRV DASH DOGE DOT EGLD ENJ EOS ETC ETH FARTCOIN FIL FLOKI FTM FTT GRASS GRT HBAR HYPE ICP INJ IOTA JTO JUP KAITO KAVA KSM LDO LINK LIT LTC LUNA MANA MATIC MOODENG NEAR NEO OMG ONDO ONE ONT OP ORDI PENGU PEPE PNUT POL POPCAT PUMP QTUM RATS RENDER RUNE S SAND SHIB SNX SOL SRM STX SUI SUSHI TAO THETA TIA TRUMP TRX UNI VET VIRTUAL WAVES WIF WLD XLM XMR XPL XRP XTZ ZEC ZIL""".split())


def norm_base(base: str) -> str:
    """1000PEPE -> PEPE, SHIB1000 -> SHIB (Bybit's size prefixes/suffixes)."""
    if base == "1INCH":
        return base
    return re.sub(r"1000+$", "", re.sub(r"^1000+", "", base))


def bybit_crypto_perps() -> dict[str, str]:
    """symbol -> why it is excluded ('' = allowed), for every trading linear USDT perpetual on Bybit."""
    out, cursor, now_ms = {}, "", time.time() * 1000
    min_age = env_float("MIN_AGE_DAYS", 60)
    for _ in range(20):                                          # pages of 1000; Bybit has ~600 linear perps
        js = bybit_get("/v5/market/instruments-info?category=linear&status=Trading&limit=1000"
                       + (f"&cursor={cursor}" if cursor else ""))
        if not js or js.get("retCode") != 0:
            raise RuntimeError(f"Bybit instruments-info failed: {js and js.get('retMsg')}")
        res = js.get("result") or {}
        for it in res.get("list") or []:
            sym = it.get("symbol", "")
            if not sym.endswith("USDT") or it.get("contractType") != "LinearPerpetual":
                continue
            base, stype = sym[:-4], str(it.get("symbolType") or "").lower()
            try:
                age_d = (now_ms - float(it.get("launchTime") or 0)) / 86_400_000
            except (TypeError, ValueError):
                age_d = 0.0
            if base in STABLES or base.startswith("USD"):
                out[sym] = "stablecoin"
            elif stype not in CRYPTO_TYPES:
                out[sym] = f"TradFi ({stype})"
            elif age_d < min_age:
                out[sym] = f"listed {age_d:.0f} days ago (needs {min_age:.0f})"
            else:
                out[sym] = ""
        cursor = res.get("nextPageCursor") or ""
        if not cursor:
            break
    if not out:
        raise RuntimeError("Bybit instruments-info returned no linear perps")
    return out


def bybit_ranked() -> list[str]:
    """Every allowed crypto USDT perp on Bybit, highest 24h turnover first."""
    allowed = {s for s, why in bybit_crypto_perps().items() if not why}
    js = bybit_get("/v5/market/tickers?category=linear")
    if not js or js.get("retCode") != 0:
        raise RuntimeError(f"Bybit tickers failed: {js and js.get('retMsg')}")
    rows = []
    for t in js["result"]["list"]:
        sym = t.get("symbol", "")
        if sym not in allowed:
            continue
        try:
            rows.append((float(t.get("turnover24h", 0)), sym))
        except (TypeError, ValueError):
            continue
    rows.sort(reverse=True)
    return [s for _, s in rows]


def bybit_universe(top_n: int) -> list[str]:
    return bybit_ranked()[:top_n]


def bybit_klines(symbol: str, tf: str, now: pd.Timestamp) -> pd.DataFrame | None:
    """Closed candles only, oldest first, columns open/high/low/close/volume, index = candle open time (UTC)."""
    js = bybit_get(f"/v5/market/kline?category=linear&symbol={symbol}&interval={INTERVAL[tf]}&limit=1000")
    if not js or js.get("retCode") != 0:
        log.warning("klines failed for %s %s: %s", symbol, tf, js and js.get("retMsg"))
        return None
    lst = js.get("result", {}).get("list") or []
    if not lst:
        return None
    try:
        a = np.array([[float(x) for x in row[:6]] for row in lst])
    except (TypeError, ValueError):
        log.warning("bad kline data for %s %s", symbol, tf)
        return None
    df = pd.DataFrame(a[:, 1:6], columns=["open", "high", "low", "close", "volume"],
                      index=pd.to_datetime(a[:, 0].astype("int64"), unit="ms", utc=True).tz_convert(None))
    df = df[~df.index.duplicated()].sort_index()
    df = df[df.index + TF_DELTA[tf] <= now]                       # drop the candle still forming
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df if len(df) >= 60 else None


def local_klines(folder: Path, symbol: str, tf: str, now: pd.Timestamp) -> pd.DataFrame | None:
    """Testing: build candles from taker_data 1h CSVs."""
    p = folder / f"{symbol.replace('USDT', '')}_1h.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, usecols=["open_time", "open", "high", "low", "close", "volume"])
    d.index = pd.to_datetime(d.open_time, unit="ms"); d = d[~d.index.duplicated()].sort_index()
    d = d.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    d = d[d.index + TF_DELTA[tf] <= now]
    return d if len(d) >= 60 else None


def make_8h(d4: pd.DataFrame) -> pd.DataFrame:
    """8h candles (00/08/16 UTC) from complete pairs of 4h candles."""
    g = d4.resample("8h")
    out = g.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    out = out[g.size() == 2].dropna()
    return out


# ============================================================================ indicators (copied from the backtests)
def atr(h, l, c, n=14):
    tr = np.zeros(len(c)); tr[0] = h[0] - l[0]
    for i in range(1, len(c)):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    out = np.full(len(c), np.nan)
    if len(c) > n:
        out[n] = tr[1:n + 1].mean()
        for i in range(n + 1, len(c)):
            out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def supertrend(h, l, c, period, mult):
    a = atr(h, l, c, period); hl2 = (h + l) / 2.0
    ub = hl2 + mult * a; lb = hl2 - mult * a
    fu = np.full(len(c), np.nan); fl = np.full(len(c), np.nan); tr = np.zeros(len(c), dtype=int)
    start = period + 1
    if len(c) <= start:
        return tr, fu, fl
    fu[start] = ub[start]; fl[start] = lb[start]; tr[start] = 1
    for i in range(start + 1, len(c)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        tr[i] = (-1 if c[i] < fl[i] else 1) if tr[i - 1] == 1 else (1 if c[i] > fu[i] else -1)
    return tr, fu, fl


def supertrend_dir(H, L, C, n=10, mult=3.0):
    """TradingView ta.supertrend(3, 10) direction: +1 up, -1 down (used for the daily filter and daily systems)."""
    T = len(C); d = np.full(T, np.nan); pc = np.r_[np.nan, C[:-1]]
    tr = np.nanmax(np.vstack([H - L, np.abs(H - pc), np.abs(L - pc)]), axis=0)
    first = np.flatnonzero(np.isfinite(tr) & np.isfinite(C))
    if len(first) < n + 2:
        return d
    a = np.nan; up_prev = dn_prev = np.nan; dir_prev = 1.0; cnt = 0
    for i in range(first[0], T):
        if not (np.isfinite(H[i]) and np.isfinite(L[i]) and np.isfinite(C[i])):
            continue
        cnt += 1; a = tr[i] if not np.isfinite(a) else (a * (n - 1) + tr[i]) / n
        if cnt < n:
            continue
        hl2 = (H[i] + L[i]) / 2; up, dn = hl2 - mult * a, hl2 + mult * a
        if np.isfinite(up_prev) and np.isfinite(pc[i]):
            up = max(up, up_prev) if pc[i] > up_prev else up
            dn = min(dn, dn_prev) if pc[i] < dn_prev else dn
            if dir_prev < 0 and C[i] > dn_prev: dir_prev = 1.0
            elif dir_prev > 0 and C[i] < up_prev: dir_prev = -1.0
        up_prev, dn_prev = up, dn; d[i] = dir_prev
    return d


def structure(h, l, c, k=3):
    n = len(c); pend_h, pend_l = {}, {}
    for i in range(k, n - k):
        wh, wl = h[i - k:i + k + 1], l[i - k:i + k + 1]
        if np.isfinite(wh).all() and h[i] == wh.max(): pend_h.setdefault(i + k, h[i])
        if np.isfinite(wl).all() and l[i] == wl.min(): pend_l.setdefault(i + k, l[i])
    sh = sl = np.nan; out = np.full(n, np.nan); s = np.nan
    for t in range(n):
        if np.isfinite(sh) and c[t] > sh: s = 1.0
        elif np.isfinite(sl) and c[t] < sl: s = -1.0
        out[t] = s
        if t in pend_h: sh = pend_h[t]
        if t in pend_l: sl = pend_l[t]
    return out


def turtle(h, l, c):
    T = len(c); pos = np.full(T, np.nan)
    hiE = pd.Series(h).rolling(55).max().shift(1).to_numpy(); loE = pd.Series(l).rolling(55).min().shift(1).to_numpy()
    hiX = pd.Series(h).rolling(20).max().shift(1).to_numpy(); loX = pd.Series(l).rolling(20).min().shift(1).to_numpy()
    pc = np.r_[np.nan, c[:-1]]; trr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    N = pd.Series(trr).rolling(20).mean().to_numpy(); p, e, en = 0.0, np.nan, np.nan
    for t in range(T):
        if not (np.isfinite(c[t]) and np.isfinite(hiE[t]) and np.isfinite(N[t])): continue
        if p > 0 and (c[t] < loX[t] or c[t] < e - 2 * en): p = 0.0
        elif p < 0 and (c[t] > hiX[t] or c[t] > e + 2 * en): p = 0.0
        if p == 0:
            if c[t] > hiE[t]: p, e, en = 1.0, c[t], N[t]
            elif c[t] < loE[t]: p, e, en = -1.0, c[t], N[t]
        pos[t] = p
    return pos


# ============================================================================ Dante system
def daily_dir_at(daily: pd.DataFrame, idx: pd.DatetimeIndex, tf: str) -> np.ndarray:
    """Daily Supertrend direction of the last COMPLETED day, known at each candle's close."""
    st = supertrend_dir(daily.high.to_numpy(float), daily.low.to_numpy(float), daily.close.to_numpy(float))
    s = pd.Series(st, index=daily.index + pd.Timedelta("1D")).sort_index()
    close_t = idx + TF_DELTA[tf]
    return s.reindex(s.index.union(close_t)).ffill().reindex(close_t).to_numpy()


def dante_events(d: pd.DataFrame, daily: pd.DataFrame, tf: str, original_exit: bool) -> list[tuple[int, str, dict]]:
    """Run the tested trade rules over all closed candles. Returns events (candle index, kind, info).
    Kinds: SIGNAL (enter next open), STOP, TP1, EXIT (close at next open). A trade still open at the end is kept open."""
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    tr, fu, fl = supertrend(h, l, c, 10, 3.0)
    tr2, _, _ = supertrend(h, l, c, 10, 2.0)
    A = atr(h, l, c, 10)
    dd = daily_dir_at(daily, d.index, tf)
    vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    n = len(c); ev = []; busy = -1

    def line_stop(j, side):
        line = fl[j] if side > 0 else fu[j]
        return line - side * 0.25 * A[j] if (np.isfinite(line) and np.isfinite(A[j])) else np.nan

    i = 21
    while i < n:
        if i <= busy or tr[i] == tr[i - 1] or tr[i] == 0 or tr[i - 1] == 0:
            i += 1; continue
        side = int(tr[i])
        if not (np.isfinite(dd[i]) and dd[i] == side and np.isfinite(vavg[i]) and v[i] > 1.5 * vavg[i]):
            i += 1; continue
        stop0 = line_stop(i, side)
        if not np.isfinite(stop0):
            i += 1; continue
        ev.append((i, "SIGNAL", dict(side=side, stop=stop0, ref=c[i])))
        e_i = i + 1
        if e_i >= n:                                   # signal on the latest candle: entry is the next open
            break
        e = o[e_i]; risk = (e - stop0) * side
        if not (np.isfinite(e) and risk > 0):          # gapped past the stop at the open: backtest skips it
            ev[-1][2]["skipped"] = True
            i += 1; continue
        tp1 = e + side * 1.5 * risk; stop = stop0; got = False; exit_next = False; closed_at = None
        for j in range(e_i, n):
            if exit_next:
                closed_at = j; break                   # exit happened at this open (already announced as EXIT)
            hit = (l[j] <= stop) if side > 0 else (h[j] >= stop)
            if hit:
                px = min(stop, o[j]) if side > 0 else max(stop, o[j])
                ev.append((j, "STOP", dict(side=side, price=px, entry=e))); closed_at = j; break
            if original_exit and not got and ((h[j] >= tp1) if side > 0 else (l[j] <= tp1)):
                got = True; stop = max(stop, e) if side > 0 else min(stop, e)
                ev.append((j, "TP1", dict(side=side, price=tp1, entry=e)))
            ns = line_stop(j, side)
            if np.isfinite(ns) and tr[j] == side:
                stop = max(stop, ns) if side > 0 else min(stop, ns)
            if tr[j] == -side:
                exit_next = True; ev.append((j, "EXIT", dict(side=side, why="Supertrend flipped", entry=e, ref=c[j])))
            elif original_exit and got and j > 0 and tr2[j] == -side and tr2[j - 1] == side:
                exit_next = True; ev.append((j, "EXIT", dict(side=side, why="trail Supertrend(10,2) flipped", entry=e, ref=c[j])))
        if closed_at is None:
            break                                       # trade still open at the latest candle
        busy = closed_at; i = closed_at + 1
    return ev


# ============================================================================ daily systems + agreement
def daily_systems(daily: pd.DataFrame) -> dict[str, np.ndarray]:
    h, l, c = (daily[k].to_numpy(float) for k in ("high", "low", "close"))
    t1040 = np.sign(pd.Series(c).rolling(10).mean() - pd.Series(c).rolling(40).mean()).to_numpy()
    st = supertrend_dir(h, l, c); ms = structure(h, l, c)
    sts = np.where(np.isfinite(ms) & np.isfinite(st), np.where(st == ms, st, 0.0), np.nan)
    tu = turtle(h, l, c)
    leg = np.nanmean(np.vstack([t1040, sts, tu]), axis=0)
    mom = c / np.r_[np.full(21, np.nan), c[:-21]] - 1
    return dict(t1040=t1040, sts=sts, turtle=tu, leg=leg, mom=mom)


# ============================================================================ messages
def fmt_px(x: float) -> str:
    if not np.isfinite(x): return "?"
    if x >= 100: return f"{x:,.2f}"
    if x >= 1: return f"{x:.4f}"
    return f"{x:.6g}"


def nice(sym: str) -> str:
    return sym[:-4] if sym.endswith("USDT") else sym


def dante_lines(sym: str, tf: str, events: list, last: int, risk_pct: float) -> list[str]:
    out = []
    for i, kind, info in events:
        if i != last:
            continue
        side = info.get("side", 0); dirw = "long" if side > 0 else "short"
        if kind == "SIGNAL" and not info.get("skipped"):
            ref, stop = info["ref"], info["stop"]; dist = abs(ref - stop) / ref
            size = risk_pct / 100 / dist * 100 if dist > 0 else float("nan")
            emoji, word = ("🟢", "BUY") if side > 0 else ("🔴", "SELL")
            tag = "" if norm_base(sym[:-4]) in TESTED else " · not in backtest data"
            out.append(f"{emoji} **{word} {nice(sym)}** ({tf}) — enter NOW, signal candle closed ≈ {fmt_px(ref)} · stop {fmt_px(stop)} "
                       f"({dist*100:.1f}%) · size ≈ {size:.1f}% of account at {risk_pct}% risk{tag}")
        elif kind == "EXIT":
            out.append(f"⚪ **EXIT {nice(sym)} {dirw}** ({tf}) — {info['why']}, close NOW ≈ {fmt_px(info['ref'])}")
        elif kind == "STOP":
            pnl = side * (info["price"] / info["entry"] - 1) * 100
            out.append(f"🟠 **STOPPED {nice(sym)} {dirw}** ({tf}) at {fmt_px(info['price'])} ({pnl:+.1f}% on price)")
        elif kind == "TP1":
            out.append(f"🔵 **TP1 {nice(sym)} {dirw}** ({tf}) — take 50% off at {fmt_px(info['price'])}, stop to break-even")
    return out


def chunks(lines: list[str], header: str) -> list[str]:
    msgs, cur = [], header
    for ln in lines:
        if len(cur) + len(ln) + 1 > DISCORD_LIMIT:
            msgs.append(cur); cur = header + " (cont.)"
        cur += "\n" + ln
    msgs.append(cur)
    return msgs


# ============================================================================ discord
def post_discord(url: str, text: str, tries: int = 4) -> bool:
    body = json.dumps({"content": text, "allowed_mentions": {"parse": []}}).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=body, method="POST",
                                         headers={"Content-Type": "application/json", "User-Agent": "dante-notify/1.0"})
            with urllib.request.urlopen(req, timeout=20):
                return True
        except urllib.error.HTTPError as e:
            if e.code == 429:
                try:
                    wait = float(json.loads(e.read().decode()).get("retry_after", 2))
                except (ValueError, json.JSONDecodeError, OSError):
                    wait = 2.0
                time.sleep(min(wait, 30) + 0.5); continue
            if e.code in (401, 403, 404):
                log.error("Discord rejected the webhook (HTTP %s): check DISCORD_WEBHOOK_URL", e.code)
                return False
            log.warning("Discord HTTP %s (try %d)", e.code, k + 1); time.sleep(2 * (k + 1))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            log.warning("Discord network error: %s (try %d)", e, k + 1); time.sleep(2 * (k + 1))
    return False


# ============================================================================ state
def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    except (OSError, json.JSONDecodeError) as e:
        log.error("state file unreadable (%s): starting fresh, no old alerts will be resent", e)
        return {"_reset": True}


def save_state(st: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, STATE_FILE)                 # atomic


# ============================================================================ --why: explain missing alerts
def melb(ts: pd.Timestamp) -> str:
    try:
        from zoneinfo import ZoneInfo
        t = ts.tz_localize("UTC").tz_convert(ZoneInfo("Australia/Melbourne"))
        return t.strftime("%-I%p").lower() + t.strftime(" %a Melb")
    except Exception:
        return ""


def flip_report(d: pd.DataFrame, daily: pd.DataFrame, tf: str, alerts_on: bool, days_back: int = 30, n_last: int = 8) -> list[str]:
    """Every Supertrend(10,3) flip in the last `days_back` days, with what the tested rules did with it (same
    dante_events() the alerts use, so the answer is exactly what the notifier would have sent)."""
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    tr, fu, fl = supertrend(h, l, c, 10, 3.0)
    A = atr(h, l, c, 10)
    dd = daily_dir_at(daily, d.index, tf)
    vavg = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    ev = dante_events(d, daily, tf, original_exit=(tf == "12h"))
    n = len(c)
    sig = {i: info for i, k, info in ev if k == "SIGNAL"}
    exits = {i for i, k, _ in ev if k == "EXIT"}
    windows, cur = [], None                                 # (signal candle, candle the trade is closed on)
    for i, k, info in ev:
        if k == "SIGNAL" and not info.get("skipped"):
            cur = (i, info["side"])
        elif k == "STOP" and cur is not None:
            windows.append((cur[0], i, cur[1], "STOP")); cur = None
        elif k == "EXIT" and cur is not None:
            windows.append((cur[0], i + 1, cur[1], "EXIT")); cur = None
    cutoff = d.index[-1] - pd.Timedelta(days=days_back)
    flips = [i for i in range(21, n) if tr[i] != tr[i - 1] and tr[i] != 0 and tr[i - 1] != 0 and d.index[i] >= cutoff]
    out = []
    for i in flips[-n_last:]:
        side = int(tr[i]); when = d.index[i] + TF_DELTA[tf]
        vr = v[i] / vavg[i] if np.isfinite(vavg[i]) and vavg[i] > 0 else float("nan")
        line = fl[i] if side > 0 else fu[i]
        sent = "alert sent" if alerts_on else "signal, but this timeframe's alerts are off"
        if i in sig and not sig[i].get("skipped"):
            why = f"{'BUY' if side > 0 else 'SELL'} {sent}"
        elif i in sig:
            why = "skipped: the next candle opened past the stop (the backtest skips these)"
        elif i in exits:
            why = f"EXIT {sent}: it closed the open {'short' if side > 0 else 'long'} (no new trade on the candle a trade exits)"
        elif any(a < i <= b for a, b, _, _ in windows):
            a, b, s0, how = next(w for w in windows if w[0] < i <= w[1])
            if how == "STOP" and b == i:
                why = (f"STOPPED {'alert sent' if alerts_on else '(alerts off for this timeframe)'}: the open "
                       f"{'long' if s0 > 0 else 'short'} hit its stop on this candle, so no new trade (as tested)")
            else:
                why = "skipped: the open trade closed on this candle"
        elif not (np.isfinite(dd[i]) and dd[i] == side):
            why = (f"skipped: daily trend is {'up' if dd[i] > 0 else 'down'}, so only {'longs' if dd[i] > 0 else 'shorts'} are taken"
                   if np.isfinite(dd[i]) else "skipped: daily trend unknown")
        elif not (np.isfinite(vr) and vr > 1.5):
            why = f"skipped: volume {vr:.1f}x the 20-candle average (needs more than 1.5x)"
        elif not (np.isfinite(line) and np.isfinite(A[i])):
            why = "skipped: no stop level yet"
        else:
            why = "skipped: right after the previous trade closed"
        out.append(f"   {tf:<3} {when:%d %b %H:%M} UTC ({melb(when)}) flip {'UP  ' if side > 0 else 'DOWN'} at {fmt_px(c[i])} -> {why}")
    if not flips:
        out.append(f"   {tf:<3} no Supertrend flips in the last {days_back} days")
    if cur is not None:
        out.append(f"   {tf:<3} open now: {'LONG' if cur[1] > 0 else 'SHORT'} since {d.index[cur[0]] + TF_DELTA[tf]:%d %b %H:%M} UTC")
    return out


def why(coins: str, local: Path | None, now: pd.Timestamp) -> int:
    """python3 dante_notify.py --why BTC,AAVE : read-only, sends nothing, changes no state."""
    tfs_on = [t.strip() for t in os.environ.get("TIMEFRAMES", "4h,8h").split(",") if t.strip() in ("4h", "8h", "12h")] or ["4h", "8h"]
    fetch = (lambda s, tf: local_klines(local, s, tf, now)) if local else (lambda s, tf: bybit_klines(s, tf, now))
    try:
        runs = [ln for ln in (HERE / "notify.log").read_text(errors="replace").splitlines()[-400:] if "done:" in ln]
        print("last notifier run (server clock): " + (runs[-1][:19] if runs else "none in notify.log"))
    except OSError:
        print("last notifier run: no notify.log next to the script")
    print(f"alerts on for: {', '.join(tfs_on)}" + ("" if "12h" in tfs_on else "  (12h is off: add TIMEFRAMES=4h,8h,12h to .env to get it)"))
    top_n = int(env_float("TOP_N", 60))
    ranked, kinds = None, {}
    if not local:
        try:
            kinds = bybit_crypto_perps(); ranked = bybit_ranked()
        except Exception as e:
            print(f"could not read Bybit's coin list: {e}")
    for coin in [x.strip().upper() for x in coins.split(",") if x.strip()]:
        sym = coin if coin.endswith("USDT") else coin + "USDT"
        print(f"\n{nice(sym)}")
        if kinds.get(sym):
            print(f"   skipped: {kinds[sym]} -> never gets alerts"); continue
        if norm_base(sym[:-4]) not in TESTED:
            print("   note: not in our backtest data (alerts still on)")
        if ranked is not None:
            if sym not in ranked:
                print(f"   {sym} not found on Bybit"); continue
            r = ranked.index(sym) + 1
            print(f"   rank {r} by 24h volume among crypto perps -> {'IN' if r <= top_n else 'NOT IN'} the alert list (top {top_n})")
        daily, d4 = fetch(sym, "1D"), fetch(sym, "4h")
        if daily is None or d4 is None:
            print("   no candle data"); continue
        d12 = fetch(sym, "12h")
        for tf, d in (("4h", d4), ("8h", make_8h(d4)), ("12h", d12)):
            if d is None or len(d) < 60:
                print(f"   {tf:<3} not enough candles"); continue
            for ln in flip_report(d, daily, tf, tf in tfs_on):
                print(ln)
        # daily trend systems: every change in the last 30 days goes in the next 11am daily message
        S = daily_systems(daily); cutoff = daily.index[-1] - pd.Timedelta(days=30); rows = []
        for k, nm in {"t1040": "Trend 10/40", "sts": "ST+structure", "turtle": "Turtle S2"}.items():
            a = S[k]
            for i in range(1, len(a)):
                if daily.index[i] >= cutoff and np.isfinite(a[i]) and np.isfinite(a[i - 1]) and a[i] != a[i - 1]:
                    w = "BUY" if a[i] > 0 else "SELL" if a[i] < 0 else "EXIT"
                    rows.append((daily.index[i], f"   1D  day {daily.index[i]:%d %b}: {w} {nm} -> in the daily message "
                                                 f"sent {daily.index[i] + pd.Timedelta('1D'):%a %d %b} 11am Melb"))
        for _, ln in sorted(rows):
            print(ln)
        if not rows:
            print("   1D  no daily trend system changes in the last 30 days")
    print("\nA flip shown as 'skipped' was filtered out by the tested rules (no alert, by design). The TradingView "
          "indicator marks those with an X. Charts on 1h, 2h, 6h or daily show signals that are never alerted "
          "(those timeframes did not pass testing).")
    return 0


# ============================================================================ main
# ============================================================================ alert journal + --track (added 1 Jan 2027)
JOURNAL = HERE / "alerts.csv"
FEE_SIDE = 0.00085                       # same cost as the backtest (taker + slippage, per side)


def journal(sym: str, tf: str, d: pd.DataFrame, events: list, k: int) -> None:
    """Append every alert that is about to be sent to alerts.csv (one line each). Never raises."""
    try:
        rows = []
        for i, kind, info in events:
            if i != k or (kind == "SIGNAL" and info.get("skipped")):
                continue
            px = info.get("ref", info.get("price", np.nan))
            rows.append(f"{(d.index[i] + TF_DELTA[tf]).isoformat()},{sym},{tf},{kind},{info.get('side', 0)},"
                        f"{px:.10g},{info.get('stop', np.nan):.10g}")
        if rows:
            new = not JOURNAL.exists()
            with open(JOURNAL, "a") as f:
                if new:
                    f.write("candle_closed_utc,symbol,tf,kind,side,price,stop\n")
                f.write("\n".join(rows) + "\n")
    except Exception as e:
        log.warning("could not write alerts.csv: %s", e)


def replay_trades(sym: str, tf: str, d: pd.DataFrame, daily: pd.DataFrame, since: pd.Timestamp) -> list[dict]:
    """Every trade the alert rules took whose SIGNAL candle closed on/after `since`, with its result in R after fees.
    Uses dante_events, the exact function that produces the Discord alerts."""
    ev = dante_events(d, daily, tf, original_exit=(tf == "12h"))
    o, c = d.open.to_numpy(float), d.close.to_numpy(float)
    out, cur = [], None
    for i, kind, info in ev:
        if kind == "SIGNAL":
            if info.get("skipped") or i + 1 >= len(d):
                cur = None
                if i + 1 >= len(d) and d.index[i] + TF_DELTA[tf] >= since:
                    out.append(dict(sym=sym, tf=tf, side=info["side"], signal=d.index[i] + TF_DELTA[tf],
                                    entry=np.nan, stop=info["stop"], status="enter now", R=np.nan))
                continue
            e = o[i + 1]
            cur = dict(sym=sym, tf=tf, side=info["side"], signal=d.index[i] + TF_DELTA[tf], entry=e, stop=info["stop"],
                       risk=abs(e - info["stop"]), half=None, status="open", R=np.nan, exit=np.nan)
            if cur["signal"] >= since:
                out.append(cur)
            else:
                pass                                 # older trade: followed for its exits, not reported
        elif cur is None:
            continue
        elif kind == "TP1":
            cur["half"] = info["price"]
        elif kind in ("STOP", "EXIT"):
            if kind == "STOP":
                px = info["price"]
            else:
                px = o[i + 1] if i + 1 < len(d) else np.nan
            if np.isfinite(px):
                cur.update(status="stopped" if kind == "STOP" else "exited", exit=px, closed=d.index[min(i + 1, len(d) - 1)])
            else:
                cur.update(status="exit now", exit=c[-1])
            cur = None
    for t in out:                                              # R after fees; open trades marked to the last close
        if not np.isfinite(t.get("entry", np.nan)):
            continue
        px = t["exit"] if np.isfinite(t.get("exit", np.nan)) else c[-1]
        if t["status"] == "open":
            t["exit"] = px
        s, e, r = t["side"], t["entry"], t["risk"]
        if t.get("half") is not None:                          # 12h: half off at TP1
            gross = 0.5 * s * (t["half"] - e) + 0.5 * s * (px - e)
        else:
            gross = s * (px - e)
        t["R"] = (gross - FEE_SIDE * (e + px)) / r if r > 0 else np.nan
    return out


def track(local: Path | None, now: pd.Timestamp, since: pd.Timestamp, post: bool) -> int:
    """python3 dante_notify.py --track [--since 2026-12-01] [--post] : replays the alert rules and prints what every
    alert since `since` made (R after fees, and % of account at your RISK_ settings). Read-only; --post also sends
    the summary to Discord."""
    tfs = [t.strip() for t in os.environ.get("TIMEFRAMES", "4h,8h").split(",") if t.strip() in ("4h", "8h", "12h")] or ["4h", "8h"]
    risk = {"4h": env_float("RISK_4H", 0.5), "8h": env_float("RISK_8H", 0.35), "12h": env_float("RISK_12H", 0.25)}
    if os.environ.get("COINS"):
        syms = [x.strip().upper() + ("" if x.strip().upper().endswith("USDT") else "USDT") for x in os.environ["COINS"].split(",") if x.strip()]
    elif local:
        syms = sorted(p.name.replace("_1h.csv", "") + "USDT" for p in local.glob("*_1h.csv"))
    else:
        syms = bybit_universe(int(env_float("TOP_N", 60)))
    fetch = (lambda x, tf: local_klines(local, x, tf, now)) if local else (lambda x, tf: bybit_klines(x, tf, now))
    trades = []
    for sym in syms:
        try:
            daily = fetch(sym, "1D"); d4 = fetch(sym, "4h"); d12 = fetch(sym, "12h") if "12h" in tfs else None
        except Exception as e:
            log.warning("%s: fetch error %s", sym, e); continue
        if daily is None or d4 is None:
            continue
        for tf, d in (("4h", d4), ("8h", make_8h(d4)), ("12h", d12)):
            if tf in tfs and d is not None and len(d) >= 60:
                try:
                    trades += replay_trades(sym, tf, d, daily, since)
                except Exception as e:
                    log.warning("%s %s: replay error %s", sym, tf, e)
    expect = {"4h": 0.169, "8h": 0.235, "12h": None}
    lines = [f"📒 **Alert check** — every alert since {since.strftime('%d %b %Y')} (top {len(syms)} coins now, "
             f"fees 0.085%/side, open trades marked to the last close)"]
    for tf in tfs:
        tt = [t for t in trades if t["tf"] == tf and np.isfinite(t.get("R", np.nan))]
        done = [t for t in tt if t["status"] in ("stopped", "exited")]; op = [t for t in tt if t["status"] not in ("stopped", "exited")]
        if not tt:
            lines.append(f"**{tf}:** no alerts in this window"); continue
        Rd = np.array([t["R"] for t in done]) if done else np.array([])
        Ro = np.array([t["R"] for t in op]) if op else np.array([])
        tot = Rd.sum() + Ro.sum()
        lines.append(f"**{tf}:** {len(done)} closed, win {100 * (Rd > 0).mean() if len(Rd) else 0:.0f}%, "
                     f"avg {Rd.mean() if len(Rd) else 0:+.2f}R, closed {Rd.sum():+.1f}R · {len(op)} open {Ro.sum():+.1f}R · "
                     f"total {tot:+.1f}R = {tot * risk[tf]:+.1f}% of account at {risk[tf]}% risk"
                     + (f" (backtest expects {expect[tf]:+.3f}R a trade)" if expect.get(tf) else ""))
    lines.append("")
    for t in sorted(trades, key=lambda t: t["signal"]):
        if not np.isfinite(t.get("R", np.nan)):
            lines.append(f"  {t['signal'].strftime('%d %b %H:%M')} {t['tf']:>3} {'BUY ' if t['side'] > 0 else 'SELL'} "
                         f"{nice(t['sym']):<10} {t['status']}")
            continue
        lines.append(f"  {t['signal'].strftime('%d %b %H:%M')} {t['tf']:>3} {'BUY ' if t['side'] > 0 else 'SELL'} {nice(t['sym']):<10} "
                     f"in {fmt_px(t['entry'])} → {fmt_px(t['exit'])} {t['status']:<8} {t['R']:+.2f}R")
    if len(syms) and not local:
        lines.append("\nNote: coins are today's top list; a coin that left the list since then is not included. "
                     "alerts.csv (written from now on) records exactly what was sent.")
    print("\n".join(lines))
    if post:
        url = (os.environ.get("DANTE_WEBHOOK_URL") or os.environ.get("DISCORD_WEBHOOK_URL", "")).strip()
        if not url.startswith("https://discord"):
            log.error("no Discord webhook in .env"); return 2
        summary = [ln for ln in lines if not ln.startswith("  ")]
        for m in chunks(summary[1:], summary[0]):
            post_discord(url, m)
    return 0



def track_agree(local: Path | None, now: pd.Timestamp, since: pd.Timestamp, hold_days: int = 7) -> int:
    """python3 dante_notify.py --track-agree [--since 2026-12-01] : replays the daily "Everything agrees" picks
    (momentum top 6 + trend leg long, the same code as the daily summary) and scores every NEW pick: buy at the
    daily close it appeared on, sell `hold_days` later (or mark to the last close if that hasn't come yet), fees
    0.085% a side. Benchmark: the average of ALL coins over the same days. ★ = all 3 trend systems long. Read-only.
    Default coins: the tested list (what the daily book uses); --all = every crypto perp in the top 60."""
    if os.environ.get("COINS"):
        syms = [x.strip().upper() + ("" if x.strip().upper().endswith("USDT") else "USDT") for x in os.environ["COINS"].split(",") if x.strip()]
    elif local:
        syms = sorted(p.name.replace("_1h.csv", "") + "USDT" for p in local.glob("*_1h.csv"))
    elif "--all" in sys.argv:
        syms = bybit_universe(int(env_float("TOP_N", 60)))
    else:                                    # default: the tested coins, as the daily book uses
        syms = [x for x in bybit_ranked() if norm_base(x[:-4]) in TESTED][:int(env_float("TOP_N", 60))]
    fetch = (lambda x: local_klines(local, x, "1D", now)) if local else (lambda x: bybit_klines(x, "1D", now))
    S, C = {}, {}
    for sym in syms:
        try:
            d = fetch(sym)
        except Exception as e:
            log.warning("%s: fetch error %s", sym, e); continue
        if d is None or len(d) < 60:
            continue
        sy = daily_systems(d)
        S[sym] = pd.DataFrame({k: sy[k] for k in ("leg", "mom", "t1040", "sts", "turtle")}, index=d.index)
        C[sym] = d.close
    if len(S) < 12:
        print("not enough coins with daily data"); return 1
    close = pd.DataFrame(C).sort_index(); days = close.index[close.index >= since.normalize() - pd.Timedelta(days=1)]
    picks, prev = [], set()
    for k, day in enumerate(days):
        rows = []
        for sym, df in S.items():
            if day in df.index:
                r = df.loc[day]
                if np.isfinite(r.mom):
                    rows.append((sym, r.mom, r.leg, r.t1040 == 1 and r.sts == 1 and r.turtle == 1))
        if len(rows) < 12:
            prev = set(); continue
        top = {x[0] for x in sorted(rows, key=lambda x: -x[1])[:6]}
        agree = {x[0] for x in rows if x[0] in top and np.isfinite(x[2]) and x[2] > 0}
        star = {x[0] for x in rows if x[3]}
        if day >= since.normalize():
            for sym in sorted(agree - prev):
                picks.append(dict(day=day, sym=sym, star=sym in star))
        prev = agree
    if not picks:
        print("no new agree picks in this window"); return 0
    out = []
    for p in picks:
        col = close[p["sym"]].dropna(); i0 = col.index.get_loc(p["day"])
        i1 = min(i0 + hold_days, len(col) - 1); done = i0 + hold_days <= len(col) - 1
        r = col.iloc[i1] / col.iloc[i0] - 1 - 2 * FEE_SIDE
        span = close.loc[p["day"]:col.index[i1]]
        bench = (span.iloc[-1] / span.iloc[0] - 1).dropna().mean() - 2 * FEE_SIDE if len(span) > 1 else 0.0
        out.append(dict(p, ret=r, bench=bench, days=i1 - i0, done=done))
    df = pd.DataFrame(out)
    def line(x, nm):
        return (f"{nm}: {len(x)} picks, avg {x.ret.mean()*100:+.1f}% vs all coins {x.bench.mean()*100:+.1f}% "
                f"(edge {(x.ret - x.bench).mean()*100:+.1f}%), winners {100*(x.ret > 0).mean():.0f}%")
    print(f"✅ Everything-agrees picks since {since.strftime('%d %b %Y')} ({len(S)} coins, hold {hold_days} days, fees incl.)")
    print("  " + line(df, "all picks"))
    if df.star.any(): print("  " + line(df[df.star], "★ picks (all 3 trend systems long)"))
    if (~df.star).any(): print("  " + line(df[~df.star], "non-★ picks"))
    print("")
    for r in out:
        print(f"  {r['day'].strftime('%d %b')}  {nice(r['sym']):<10}{'★' if r['star'] else ' '}  {r['ret']*100:+6.1f}%  "
              f"(all coins {r['bench']*100:+5.1f}%)  {r['days']}d{'' if r['done'] else ' so far'}")
    if not local:
        print("\nNote: tested coins only (add --all for every crypto perp); ranked by today's volume, so it can differ a little from what you were sent.")
    return 0


def main() -> int:
    args = sys.argv[1:]
    dry = "--dry-run" in args; force = "--force" in args
    local = Path(args[args.index("--local") + 1]) if "--local" in args else None
    load_env()
    if "--track-agree" in args:
        now_t = pd.Timestamp(args[args.index("--now") + 1]) if "--now" in args else pd.Timestamp(datetime.now(timezone.utc)).tz_convert(None)
        since = pd.Timestamp(args[args.index("--since") + 1]) if "--since" in args else now_t - pd.Timedelta(days=30)
        return track_agree(local, now_t, since)
    if "--track" in args:
        now_t = pd.Timestamp(args[args.index("--now") + 1]) if "--now" in args else pd.Timestamp(datetime.now(timezone.utc)).tz_convert(None)
        since = pd.Timestamp(args[args.index("--since") + 1]) if "--since" in args else now_t - pd.Timedelta(days=30)
        return track(local, now_t, since, "--post" in args)
    if "--why" in args:
        now_w = pd.Timestamp(args[args.index("--now") + 1]) if "--now" in args else pd.Timestamp(datetime.now(timezone.utc)).tz_convert(None)
        return why(args[args.index("--why") + 1] if len(args) > args.index("--why") + 1 else "BTC", local, now_w)
    url = (os.environ.get("DANTE_WEBHOOK_URL") or os.environ.get("DISCORD_WEBHOOK_URL", "")).strip()
    if not dry and not (url.startswith("https://discord.com/api/webhooks/") or url.startswith("https://discordapp.com/api/webhooks/")):
        log.error("DISCORD_WEBHOOK_URL missing or not a Discord webhook (set it in .env). Use --dry-run to test.")
        return 2
    send = (lambda t: print(t + "\n" + "-" * 40)) if dry else (lambda t: post_discord(url, t))
    if "--test-webhook" in args:
        ok = send("✅ Dante notifier connected. You'll get Dante 4h/8h/12h trade alerts and a daily book summary.")
        return 0 if ok or dry else 1

    now = pd.Timestamp(args[args.index("--now") + 1]) if "--now" in args else pd.Timestamp(datetime.now(timezone.utc)).tz_convert(None)
    risk = {"4h": env_float("RISK_4H", 0.5), "8h": env_float("RISK_8H", 0.35), "12h": env_float("RISK_12H", 0.25)}
    if os.environ.get("COINS"):
        syms = [s.strip().upper() + ("" if s.strip().upper().endswith("USDT") else "USDT") for s in os.environ["COINS"].split(",") if s.strip()]
    elif local:
        syms = sorted(p.name.replace("_1h.csv", "") + "USDT" for p in local.glob("*_1h.csv"))
    else:
        syms = bybit_universe(int(env_float("TOP_N", 60)))
    log.info("universe: %d coins", len(syms))
    fetch = (lambda s, tf: local_klines(local, s, tf, now)) if local else (lambda s, tf: bybit_klines(s, tf, now))

    state = load_state(); first_run = not state or state.get("_reset")
    tfs = [t.strip() for t in os.environ.get("TIMEFRAMES", "4h,8h").split(",") if t.strip() in ("4h", "8h", "12h")] or ["4h", "8h"]
    trade_lines = {tf: [] for tf in tfs}; latest = {}
    open_now = {tf: [0, 0] for tf in trade_lines}          # [longs, shorts] open after the latest candle
    daily_by = {}; fails = 0
    for n_s, sym in enumerate(syms):
        try:
            daily = fetch(sym, "1D"); d4 = fetch(sym, "4h"); d12 = fetch(sym, "12h") if "12h" in tfs else None
        except Exception as e:                     # one bad coin must not stop the rest
            log.warning("%s: fetch error %s", sym, e); fails += 1; continue
        if daily is None or d4 is None:
            fails += 1; continue
        daily_by[sym] = daily
        frames = {tf: f for tf, f in (("4h", d4), ("8h", make_8h(d4)), ("12h", d12)) if tf in tfs}
        for tf, d in frames.items():
            if d is None or len(d) < 60:
                continue
            last_ts = d.index[-1]; key = f"{tf}"
            latest[key] = max(latest.get(key, last_ts), last_ts)
            done = pd.Timestamp(state.get(key)) if state.get(key) else None
            if not force and done is not None and last_ts <= done:
                continue
            if first_run and not force:
                continue                            # first run: record position only, don't flood old signals
            try:
                ev = dante_events(d, daily, tf, original_exit=(tf == "12h"))
            except Exception as e:
                log.warning("%s %s: rule error %s", sym, tf, e); continue
            last_i = len(d) - 1; st_side = 0
            for i_, kind_, info_ in ev:                      # replay: is a trade open after the latest candle?
                if kind_ == "SIGNAL" and not info_.get("skipped"): st_side = info_["side"]
                elif kind_ in ("STOP",) or (kind_ == "EXIT"): st_side = 0
            if st_side > 0: open_now[tf][0] += 1
            elif st_side < 0: open_now[tf][1] += 1
            # include every new candle since the last run (missed runs), oldest first
            new_idx = [k for k in range(len(d)) if (done is None or d.index[k] > done)] if not force else [len(d) - 1]
            for k in new_idx[-6:]:
                new_lines = dante_lines(sym, tf, ev, k, risk[tf])
                trade_lines[tf] += new_lines
                if new_lines and not dry:
                    journal(sym, tf, d, ev, k)
    if len(daily_by) < max(5, len(syms) // 2):
        msg = f"⚠️ Dante notifier: data failed for {fails} of {len(syms)} coins, alerts skipped this run."
        log.error(msg); send(msg); return 1

    # ---------------- trade alerts
    for tf in tfs:
        if trade_lines[tf]:
            ts = latest.get(tf); when = (ts + TF_DELTA[tf]).strftime("%d %b %H:%M UTC") if ts is not None else ""
            for m in chunks(trade_lines[tf], f"🔔 **Dante {tf}** — candle closed {when}"):
                send(m)

    # ---------------- daily summary (once per new daily candle)
    dlast = max(d.index[-1] for d in daily_by.values())
    done_d = pd.Timestamp(state.get("1D")) if state.get("1D") else None
    if force or (not first_run and (done_d is None or dlast > done_d)):
        sysname = {"t1040": "Trend 10/40", "sts": "ST+structure", "turtle": "Turtle S2"}
        changes, rows = [], []
        daily_all = os.environ.get("DAILY_ALL", "0") == "1"
        for sym, daily in daily_by.items():
            if daily.index[-1] != dlast or len(daily) < 60:
                continue
            if not daily_all and norm_base(sym[:-4]) not in TESTED:
                continue                     # the daily book was validated on established coins only
            S = daily_systems(daily)
            for k, nm in sysname.items():
                a, b = S[k][-1], S[k][-2]
                if np.isfinite(a) and np.isfinite(b) and a != b:
                    w = "BUY" if a > 0 else "SELL" if a < 0 else "EXIT"
                    changes.append(f"{'🟢' if a > 0 else '🔴' if a < 0 else '⚪'} {w} {nm} — {nice(sym)}")
            rows.append((sym, S["mom"][-1], S["mom"][-2], S["leg"][-1], S["leg"][-2],
                         S["t1040"][-1] == 1 and S["sts"][-1] == 1 and S["turtle"][-1] == 1, float(daily.close.iloc[-1])))
        lines = []
        mom_now = [r for r in rows if np.isfinite(r[1])]; mom_prev = [r for r in rows if np.isfinite(r[2])]
        if len(mom_now) >= 12:
            top_now = {r[0] for r in sorted(mom_now, key=lambda r: -r[1])[:6]}
            top_prev = {r[0] for r in sorted(mom_prev, key=lambda r: -r[2])[:6]} if len(mom_prev) >= 12 else set()
            agree_now = [r for r in rows if r[0] in top_now and np.isfinite(r[3]) and r[3] > 0]
            agree_prev = {r[0] for r in rows if r[0] in top_prev and np.isfinite(r[4]) and r[4] > 0}
            new = [f"{nice(r[0])}{'★' if r[5] else ''} @ {fmt_px(r[6])}" for r in agree_now if r[0] not in agree_prev]
            if not dry:                                          # record new picks with their price in alerts.csv
                try:
                    fresh = not JOURNAL.exists()
                    with open(JOURNAL, "a") as f:
                        if fresh:
                            f.write("candle_closed_utc,symbol,tf,kind,side,price,stop\n")
                        for r in agree_now:
                            if r[0] not in agree_prev:
                                f.write(f"{(dlast + TF_DELTA['1D']).isoformat()},{r[0]},1D,AGREE{'_STAR' if r[5] else ''},1,{r[6]:.10g},nan\n")
                except Exception as e:
                    log.warning("could not write agree picks to alerts.csv: %s", e)
            still = [f"{nice(r[0])}{'★' if r[5] else ''}" for r in agree_now if r[0] in agree_prev]
            lines.append(f"✅ **Everything agrees — NEW LONG:** {', '.join(new) if new else 'none'}")
            if still:
                lines.append(f"   still agreeing: {', '.join(still)}")
            lines.append("   (momentum top 6 + trend leg long, hold ~7 days · ★ = all 3 trend systems long · @ = daily close)")
        lines.append("")
        lines.append(f"**Daily trend systems — changes ({len(changes)}):**" if changes else "Daily trend systems: no changes.")
        lines += changes
        for m in chunks(lines, f"📅 **Dante Book daily** — day ending {dlast.strftime('%a %d %b')} (closed 00:00 UTC) · {len(rows)} coins"):
            send(m)

    # ---------------- remember what was processed
    for k, ts in latest.items():
        state[k] = str(ts)
    state["1D"] = str(dlast); state.pop("_reset", None)
    if not dry:
        save_state(state)
    if first_run and not force:
        send("✅ Dante notifier started. From the next candle close you'll get new signals only.")
    log.info("done: %s", {k: len(v) for k, v in trade_lines.items()})
    return 0


if __name__ == "__main__":
    handler = logging.handlers.RotatingFileHandler(HERE / "notify.log", maxBytes=2_000_000, backupCount=3)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[handler, logging.StreamHandler(sys.stderr)])
    try:
        with open(LOCK_FILE, "w") as lf:
            try:
                fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log.warning("another run is still going, exiting"); sys.exit(0)
            sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        log.exception("unexpected error")
        sys.exit(1)
