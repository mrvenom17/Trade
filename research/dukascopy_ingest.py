"""Download Dukascopy M1 bid/ask candles (optionally ticks) into Parquet, one symbol per run.

    python research/dukascopy_ingest.py --from 2025-01-01 --to 2026-11-30
    python research/dukascopy_ingest.py --ticks --from 2026-11-02 --to 2026-11-06
    python research/dukascopy_ingest.py --bid-only --from 2020-01-01 --to 2024-12-31
    python research/dukascopy_ingest.py --symbol EURUSD --bid-only --from 2020-01-01 --to 2024-12-31

Symbols (SYMBOLS): XAUUSD, EURUSD, USDJPY, USATECHIDXUSD (Nasdaq 100 CFD), LIGHTCMDUSD (WTI CFD). Each has an explicit .bi5
integer price divisor and a plausible price range; every decoded day is checked against the range, so
a wrong divisor (a factor of 10 off) stops the run at the first file instead of writing bad prices.
Output: research/data/<symbol>_m1_<year>.parquet (e.g. eurusd_m1_2020.parquet) with
  ts (UTC, ms) · bid_o/h/l/c · ask_o/h/l/c · volume · spread (= ask_c - bid_c)
--bid-only fetches half the files: ask_* and spread are null (never synthesized here), volume is
bid volume only, and research refuses such bars unless a constant --spread-override is given
(walk_forward.apply_spread_override), so a synthetic spread is never read as Dukascopy's.
A year file is all bid-only or all bid/ask; merging the two kinds is refused.
Raw .bi5 files are cached under research/data/raw/, so reruns only fetch what is missing and
rebuilding a year from cache is fast. Dukascopy rate-limits hard (HTTP 429): keep --workers low.
Minutes with no ticks (zero volume on both sides and a flat bar, e.g. the weekend filler)
are dropped, matching MT5, which has no bar without ticks.
"""
import argparse
import lzma
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parent / "data"
URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{d.year:04d}/{m:02d}/{d.day:02d}/{name}"   # month is 0-based
SYMBOLS = {                        # .bi5 integer price divisor, plausible price range
    "XAUUSD": (1e3, (1000.0, 10000.0)),
    "EURUSD": (1e5, (0.80, 1.50)),
    "USDJPY": (1e3, (80.0, 200.0)),
    "USATECHIDXUSD": (1e3, (5000.0, 40000.0)),   # divisor 1e3 as for Dukascopy indices; the range check verifies it
    "LIGHTCMDUSD": (1e3, (1.0, 200.0)),          # WTI CFD, USD/bbl (contract 100 bbl); rolled, never negative:
                                                 # 2020-01-15 57.35-58.34, 2020-04-21 low 6.495 (checked)
}
SCALE = {s: v[0] for s, v in SYMBOLS.items()}
CANDLE = np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])
TICK = np.dtype([("ms", ">i4"), ("ask", ">i4"), ("bid", ">i4"), ("av", ">f4"), ("bv", ">f4")])
UA = {"User-Agent": "Mozilla/5.0 (compatible; msle-research)"}
MIN_GAP_S = 1.0                    # between any two requests, across all workers
TIMEOUT_S = 180.0                  # per socket operation
_gate = threading.Lock()
_last = [0.0]


def _polite():
    with _gate:
        wait = _last[0] + MIN_GAP_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()


def fetch(url: str, path: Path, tries: int = 12) -> bytes:
    """Cached GET. 404 and empty bodies are cached as empty files (no data that hour/day)."""
    if path.exists():
        return path.read_bytes()
    t_first = time.monotonic()
    for i in range(tries):
        _polite()
        t = time.monotonic()
        try:
            # Dukascopy sometimes holds a response 30-60 s before sending it: a short timeout throws that away
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=TIMEOUT_S) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                data = b""
                break
            if e.code not in (429, 500, 502, 503, 504):
                raise
            why = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            why = type(e).__name__
        print(f"  retry {i + 1} {path.parent.relative_to(DATA / 'raw')}/{path.name}: {why} after {time.monotonic() - t:.1f}s", flush=True)
        time.sleep(min(120.0, 5.0 * 2 ** i) + random.random())     # 429/503: Dukascopy throttling
    else:
        raise RuntimeError(f"giving up on {url}")
    print(f"  ok {time.monotonic() - t:.1f}s {path.parent.relative_to(DATA / 'raw')}/{path.name}"
          + (f" ({i} retries, {time.monotonic() - t_first:.0f}s total)" if i else "")
          + (" [404: no data]" if not data else ""), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return data


def decode(data: bytes, dtype: np.dtype) -> np.ndarray:
    return np.frombuffer(lzma.decompress(data), dtype) if data else np.zeros(0, dtype)


def _url(sym, d, name):
    return URL.format(sym=sym, d=d, m=d.month - 1, name=name)


def check_prices(df: pl.DataFrame | None, sym: str, d: date, cols=("bid_l", "bid_h")) -> pl.DataFrame | None:
    """Every price inside the symbol's plausible range, or the divisor (or the symbol) is wrong."""
    if df is None or not df.height:
        return df
    lo, hi = SYMBOLS[sym][1]
    pmin, pmax = min(df[c].min() for c in cols), max(df[c].max() for c in cols)
    if not (lo <= pmin and pmax <= hi):
        raise ValueError(f"{sym} {d}: prices {pmin:g}..{pmax:g} outside {lo:g}..{hi:g}: "
                         f"wrong .bi5 divisor {SCALE[sym]:g}?")
    return df


def day_m1(sym: str, d: date, bid_only: bool = False) -> pl.DataFrame | None:
    raw = DATA / "raw" / sym / f"{d:%Y/%m/%d}"
    bid = decode(fetch(_url(sym, d, "BID_candles_min_1.bi5"), raw / "BID_m1.bi5"), CANDLE)
    if bid_only:
        return check_prices(merge_day(bid, None, d, SCALE[sym]), sym, d)
    ask = decode(fetch(_url(sym, d, "ASK_candles_min_1.bi5"), raw / "ASK_m1.bi5"), CANDLE)
    return check_prices(merge_day(bid, ask, d, SCALE[sym]), sym, d, ("bid_l", "bid_h", "ask_l", "ask_h"))


def merge_day(bid: np.ndarray, ask: np.ndarray | None, d: date, scale: float) -> pl.DataFrame | None:
    """ask=None: bid-only bars, ask_* and spread null."""
    if len(bid) == 0 or (ask is not None and len(ask) == 0):
        return None
    if ask is not None and (len(bid) != len(ask) or not np.array_equal(bid["t"], ask["t"])):
        raise ValueError(f"{d}: bid/ask candle times differ")
    quiet = (bid["v"] == 0) & (bid["h"] == bid["l"])
    live = ~(quiet & (ask["v"] == 0)) if ask is not None else ~quiet
    if not live.any():
        return None
    day0 = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())
    b = bid[live]
    cols = {"ts": (day0 + b["t"].astype(np.int64)) * 1000}
    for f in "ohlc":
        cols[f"bid_{f}"] = b[f].astype(np.float64) / scale
    if ask is None:
        cols.update({f"ask_{f}": np.full(len(b), None) for f in "ohlc"})
        cols["volume"] = b["v"].astype(np.float64)
    else:
        a = ask[live]
        cols.update({f"ask_{f}": a[f].astype(np.float64) / scale for f in "ohlc"})
        cols["volume"] = (b["v"] + a["v"]).astype(np.float64)
    df = pl.DataFrame(cols, schema_overrides={f"ask_{f}": pl.Float64 for f in "ohlc"})
    df = df.with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC"))
    return df.with_columns(spread=pl.col("ask_c") - pl.col("bid_c"))


def is_bid_only(df: pl.DataFrame) -> bool:
    return df.height > 0 and df["ask_c"].null_count() == df.height


def validate(df: pl.DataFrame) -> pl.DataFrame:
    has_ask = pl.col("ask_c").is_not_null()
    ok = ((pl.col("bid_h") >= pl.col("bid_l")) & (pl.col("bid_l") > 0)
          & (~has_ask | ((pl.col("ask_h") >= pl.col("ask_l")) & (pl.col("spread") > 0))))
    bad = df.filter(~ok).height
    if bad:
        print(f"  dropped {bad} malformed bars", file=sys.stderr)
    df = df.filter(ok).unique("ts", keep="first").sort("ts")
    return df


def day_ticks(sym: str, d: date) -> pl.DataFrame | None:
    frames = []
    for h in range(24):
        raw = DATA / "raw" / sym / f"{d:%Y/%m/%d}" / f"{h:02d}h_ticks.bi5"
        t = decode(fetch(_url(sym, d, f"{h:02d}h_ticks.bi5"), raw), TICK)
        if len(t):
            h0 = int(datetime(d.year, d.month, d.day, h, tzinfo=UTC).timestamp() * 1000)
            frames.append(pl.DataFrame({"ts": h0 + t["ms"].astype(np.int64), "bid": t["bid"] / SCALE[sym],
                                        "ask": t["ask"] / SCALE[sym], "bid_vol": t["bv"].astype(np.float64),
                                        "ask_vol": t["av"].astype(np.float64)}))
    if not frames:
        return None
    df = pl.concat(frames).with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC"))
    return check_prices(df, sym, d, ("bid", "ask"))


def days(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() != 5:              # Saturday never trades; Sunday evening does
            yield d
        d += timedelta(days=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="XAUUSD", choices=sorted(SYMBOLS))
    ap.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    ap.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    ap.add_argument("--ticks", action="store_true", help="hourly tick files instead of M1 candles")
    ap.add_argument("--bid-only", action="store_true",
                    help="BID candles only (half the files); ask/spread null, needs --spread-override in research")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gap", type=float, default=MIN_GAP_S, help="seconds between requests")
    ap.add_argument("--data-dir", type=Path, default=DATA, help="output + raw cache folder (e.g. on Google Drive)")
    args = ap.parse_args()
    globals()["MIN_GAP_S"] = args.gap
    globals()["DATA"] = args.data_dir
    DATA.mkdir(parents=True, exist_ok=True)
    todo = list(days(args.start, args.end))
    if args.ticks and args.bid_only:
        sys.exit("--bid-only applies to M1 candles, not --ticks")
    fn = day_ticks if args.ticks else (lambda sym, d: day_m1(sym, d, args.bid_only))
    with ThreadPoolExecutor(args.workers) as pool:
        results = {}
        for i, (d, df) in enumerate(zip(todo, pool.map(lambda d: fn(args.symbol, d), todo)), 1):
            results[d] = df
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} days ({d})", flush=True)
    missing = [d for d, df in results.items() if df is None and d.weekday() < 5]
    frames = [df for df in results.values() if df is not None]
    if not frames:
        sys.exit("no data in range")
    sym = args.symbol.lower()
    if args.ticks:
        out = DATA / f"{sym}_ticks_{args.start}_{args.end}.parquet"
        pl.concat(frames).sort("ts").write_parquet(out)
        print(f"wrote {out}")
    else:
        df = validate(pl.concat(frames))
        for (year,), part in df.group_by(pl.col("ts").dt.year(), maintain_order=True):
            out = DATA / f"{sym}_m1_{year}.parquet"
            if out.exists():              # merge with what is already there for that year
                old = pl.read_parquet(out)
                if is_bid_only(old) != args.bid_only:
                    sys.exit(f"{out} is {'bid-only' if is_bid_only(old) else 'bid/ask'}: refusing to merge "
                             f"{'bid-only' if args.bid_only else 'bid/ask'} bars into it (move it aside first)")
                part = validate(pl.concat([old, part]))
            part.write_parquet(out)
            print(f"wrote {out}: {part.height:,} bars")
        med = "n/a (bid-only)" if args.bid_only else f"{df['spread'].median():.3f}"
        print(f"{df.height:,} bars, median spread {med}, weekdays without data: {len(missing)}"
              + (f" (first: {missing[:5]})" if missing else ""))


if __name__ == "__main__":
    main()
