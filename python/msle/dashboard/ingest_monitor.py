"""Dukascopy download monitor: parses research/data/ingest_*.log (dukascopy_ingest.py's stdout) and lists the M1
Parquet inventory. Read-only; never touches a running download.

Log lines it understands:  "  ok 0.6s SYM/2020/05/26/BID_m1.bi5 (2 retries, 27s total)", "  retry 1 SYM/...:
HTTP 503 after 4.2s", "  120/1566 days (2020-05-19)", "wrote .../sym_m1_2024.parquet: 355,891 bars".
Rate and ETA: the log has no timestamps, so the rate is the number of raw .bi5 files of that symbol written in
the last 30 minutes (their mtimes), and ETA = files still expected / rate.
"""
import re
import time
from collections import deque
from pathlib import Path

from .research_bridge import DATA, SEAL

OK = re.compile(r"^\s+ok ([\d.]+)s (\w+)/(\d{4})/(\d\d)/(\d\d)/(\w+)\.bi5")
RETRY = re.compile(r"^\s+retry \d+ \S+: (.*?) after")
PROGRESS = re.compile(r"^\s+(\d+)/(\d+) days \((\d{4}-\d\d-\d\d)\)")
WINDOW_S = 1800
WROTE = re.compile(r"^wrote .*?(\w+)_m1_(\d{4})\.parquet")


class IngestMonitor:
    def __init__(self, data: Path = DATA, clock=time.time):
        self.data, self.clock = Path(data), clock
        self._inv: dict[Path, tuple[float, dict]] = {}

    def logs(self) -> list[dict]:
        out = []
        for p in sorted(self.data.glob("ingest*.log")):
            st = self._parse(p)
            now = self.clock()
            age = now - p.stat().st_mtime
            st["last_write_age_s"] = age
            st["active"] = age < 600 and not st["finished"]
            rate = None
            if st["active"] and st["symbol"] and (self.data / "raw" / st["symbol"]).exists():
                recent = sum(1 for f in (self.data / "raw" / st["symbol"]).rglob("*.bi5")
                             if now - f.stat().st_mtime < WINDOW_S)
                rate = recent / (WINDOW_S / 60)                                   # files / min
            st["files_per_min"] = rate
            total = st["ok"] and st["days_total"] and st["days_total"] * (1 if st["bid_only"] else 2)
            st["files_expected"] = total
            st["eta_h"] = ((total - st["ok"]) / rate / 60) if (rate and total) else None
            out.append(st)
        return out

    def _parse(self, p: Path) -> dict:
        ok = retries = 0
        codes: dict[str, int] = {}
        lat: deque = deque(maxlen=20)
        last = sym = None
        sides = set()
        days_done = days_total = None
        progress_date = None
        wrote = []
        finished = False
        with p.open(errors="replace") as f:
            for line in f:
                if m := OK.match(line):
                    ok += 1
                    lat.append(float(m.group(1)))
                    sym, last = m.group(2), f"{m.group(3)}-{m.group(4)}-{m.group(5)}"
                    sides.add(m.group(6).split("_")[0])
                elif m := RETRY.match(line):
                    retries += 1
                    why = m.group(1)
                    key = (re.search(r"HTTP (\d+)", why) or re.search(r"(\w+Error)", why))
                    k = key.group(1) if key else "other"
                    codes[k] = codes.get(k, 0) + 1
                elif m := PROGRESS.match(line):
                    days_done, days_total, progress_date = int(m.group(1)), int(m.group(2)), m.group(3)
                elif m := WROTE.match(line):
                    wrote.append(f"{m.group(1)} {m.group(2)}")
                elif "bars, median spread" in line:
                    finished = True
        return {"log": p.name, "symbol": sym, "ok": ok, "retries": retries, "retry_codes": codes,
                "http_503": codes.get("503", 0), "http_429": codes.get("429", 0),
                "recent_ok_latency_s": sum(lat) / len(lat) if lat else None, "current_date": last,
                "days_done": days_done, "days_total": days_total, "progress_date": progress_date,
                "bid_only": sides == {"BID"}, "wrote": wrote, "finished": finished}

    def raw_cached(self) -> dict[str, int]:
        raw = self.data / "raw"
        return {d.name: sum(1 for _ in d.rglob("*.bi5")) for d in sorted(raw.iterdir()) if d.is_dir()} \
            if raw.exists() else {}

    def inventory(self) -> list[dict]:
        """One row per M1 year file. Sealed (2025+) files are listed from their names only, never opened."""
        rows = []
        for p in sorted(self.data.glob("*_m1_*.parquet")):
            m = re.match(r"(\w+)_m1_(\d{4})\.parquet$", p.name)
            if not m:
                continue
            sym, year = m.group(1).upper(), int(m.group(2))
            row = {"symbol": sym, "year": year, "file": p.name, "size_mb": round(p.stat().st_size / 2**20, 1),
                   "sealed": year >= SEAL.year}
            if not row["sealed"]:
                row.update(self._meta(p))
            rows.append(row)
        return rows

    def _meta(self, p: Path) -> dict:
        import polars as pl                                                   # noqa: PLC0415
        mt = p.stat().st_mtime
        if p in self._inv and self._inv[p][0] == mt:
            return self._inv[p][1]
        n, nulls = pl.scan_parquet(p).select(pl.len(), pl.col("ask_c").null_count()).collect().row(0)
        meta = {"rows": n, "kind": "BID-only" if n and nulls == n else "BID+ASK" if nulls == 0 else "mixed"}
        self._inv[p] = (mt, meta)
        return meta
