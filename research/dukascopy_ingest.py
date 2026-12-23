"""Download Dukascopy XAUUSD M1 bid/ask candles (optionally ticks) into Parquet.

    python research/dukascopy_ingest.py --from 2025-01-01 --to 2026-11-30
    python research/dukascopy_ingest.py --ticks --from 2026-11-02 --to 2026-11-06

Output: research/data/xauusd_m1_<year>.parquet with
  ts (UTC, ms) · bid_o/h/l/c · ask_o/h/l/c · volume · spread (= ask_c - bid_c)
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
SCALE = {"XAUUSD": 1000.0}
CANDLE = np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])
TICK = np.dtype([("ms", ">i4"), ("ask", ">i4"), ("bid", ">i4"), ("av", ">f4"), ("bv", ">f4")])
UA = {"User-Agent": "Mozilla/5.0 (compatible; msle-research)"}
MIN_GAP_S = 1.0                    # between any two requests, across all workers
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
    for i in range(tries):
        _polite()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                data = b""
                break
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(min(120.0, 5.0 * 2 ** i) + random.random())     # 429/503: Dukascopy throttling
    else:
        raise RuntimeError(f"giving up on {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return data


def decode(data: bytes, dtype: np.dtype) -> np.ndarray:
    return np.frombuffer(lzma.decompress(data), dtype) if data else np.zeros(0, dtype)


def _url(sym, d, name):
    return URL.format(sym=sym, d=d, m=d.month - 1, name=name)


def day_m1(sym: str, d: date) -> pl.DataFrame | None:
    raw = DATA / "raw" / sym / f"{d:%Y/%m/%d}"
    bid = decode(fetch(_url(sym, d, "BID_candles_min_1.bi5"), raw / "BID_m1.bi5"), CANDLE)
    ask = decode(fetch(_url(sym, d, "ASK_candles_min_1.bi5"), raw / "ASK_m1.bi5"), CANDLE)
    return merge_day(bid, ask, d, SCALE[sym])


def merge_day(bid: np.ndarray, ask: np.ndarray, d: date, scale: float) -> pl.DataFrame | None:
    if len(bid) == 0 or len(ask) == 0:
        return None
    if len(bid) != len(ask) or not np.array_equal(bid["t"], ask["t"]):
        raise ValueError(f"{d}: bid/ask candle times differ")
    live = ~((bid["v"] == 0) & (ask["v"] == 0) & (bid["h"] == bid["l"]))
    if not live.any():
        return None
    day0 = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())
    b, a = bid[live], ask[live]
    cols = {"ts": (day0 + b["t"].astype(np.int64)) * 1000}
    for side, x in (("bid", b), ("ask", a)):
        for f in "ohlc":
            cols[f"{side}_{f}"] = x[f].astype(np.float64) / scale
    cols["volume"] = (b["v"] + a["v"]).astype(np.float64)
    df = pl.DataFrame(cols).with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC"))
    return df.with_columns(spread=pl.col("ask_c") - pl.col("bid_c"))


def validate(df: pl.DataFrame) -> pl.DataFrame:
    ok = ((pl.col("bid_h") >= pl.col("bid_l")) & (pl.col("ask_h") >= pl.col("ask_l"))
          & (pl.col("spread") > 0) & (pl.col("bid_l") > 0))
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
    return pl.concat(frames).with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC"))


def days(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() != 5:              # Saturday never trades; Sunday evening does
            yield d
        d += timedelta(days=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    ap.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    ap.add_argument("--ticks", action="store_true", help="hourly tick files instead of M1 candles")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gap", type=float, default=MIN_GAP_S, help="seconds between requests")
    ap.add_argument("--data-dir", type=Path, default=DATA, help="output + raw cache folder (e.g. on Google Drive)")
    args = ap.parse_args()
    globals()["MIN_GAP_S"] = args.gap
    globals()["DATA"] = args.data_dir
    DATA.mkdir(parents=True, exist_ok=True)
    todo = list(days(args.start, args.end))
    fn = day_ticks if args.ticks else day_m1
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
                part = validate(pl.concat([pl.read_parquet(out), part]))
            part.write_parquet(out)
            print(f"wrote {out}: {part.height:,} bars")
        med = df["spread"].median()
        print(f"{df.height:,} bars, median spread {med:.3f}, weekdays without data: {len(missing)}"
              + (f" (first: {missing[:5]})" if missing else ""))


if __name__ == "__main__":
    main()
