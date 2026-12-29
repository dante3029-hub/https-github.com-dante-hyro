"""stock_cache_util.py -- keep Yahoo daily prices on disk for good and only download new days (29 Dec 2026).
cached(t, cols, path, full_fetch, warm): returns the cached frame topped up with the last ~10 days. If the overlap with
the cache disagrees by more than 0.5% (a split or dividend re-adjusted Yahoo's history), the whole ticker is
re-downloaded. If Yahoo fails, the cache is used as it is. Prices never leave the server (Yahoo's terms)."""
import os, time
import pandas as pd


def _clean(d, cols):
    if d is None or d.empty: return None
    if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
    d = d.rename(columns=str.lower)
    if not set(cols) <= set(d.columns): return None
    d = d[cols].astype(float).dropna()
    d = d[(d.close > 0) & (d.high >= d.low)]
    idx = pd.DatetimeIndex(pd.to_datetime(d.index, errors="coerce")); d.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    d = d[d.index.notna()]
    return d[~d.index.duplicated()].sort_index()


def _yahoo(t, start):
    import yfinance as yf
    for k in range(3):
        try:
            return yf.download(t, start=start, auto_adjust=True, progress=False, threads=False)
        except Exception as e:
            print(f"  retry {t}: {e}", flush=True); time.sleep(5 * (k + 1))
    return None


def cached(t, cols, cache_dir, warm):
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, t.replace("/", "_") + ".csv")
    old = None
    if os.path.exists(p):
        try:
            old = pd.read_csv(p, index_col=0)
            old.index = pd.to_datetime(old.index, errors="coerce")       # always real dates, whatever pandas guessed
            old = old[old.index.notna()].sort_index()
            old = old if len(old) and set(cols) <= set(old.columns) else None
        except Exception:
            old = None
    if old is not None and time.time() - os.path.getmtime(p) < 20 * 3600:
        return old                                                    # topped up in the last 20 h
    if old is not None:
        new = _clean(_yahoo(t, (old.index[-1] - pd.Timedelta(days=10)).strftime("%Y-%m-%d")), cols)
        if new is None:
            return old                                                # Yahoo failed or stock gone: keep what we have
        ov = old.index.intersection(new.index)
        same = len(ov) > 0 and ((new.loc[ov, "close"] / old.loc[ov, "close"] - 1).abs().max() < 0.005)
        if same:
            d = pd.concat([old[old.index < new.index[0]], new]); d.to_csv(p); return d
        # overlap moved: Yahoo re-adjusted history (split/dividend) -> fall through to a full download
    d = _clean(_yahoo(t, warm), cols)
    if d is None:
        return old
    d.to_csv(p)
    return d
