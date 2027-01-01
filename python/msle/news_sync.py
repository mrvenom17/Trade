"""ForexFactory red-folder sync -> config/news_blackout.json (fail-closed).

    .venv/bin/python -m msle.news_sync            # sync if due (never inside the 10-min cooldown)
    .venv/bin/python -m msle.news_sync --force    # sync now unless inside the cooldown
    .venv/bin/python -m msle.news_sync --status   # what is cached, no network

Source: the public weekly JSON feed (nfs.faireconomy.media/ff_calendar_thisweek.json; never the HTML site).
Only impact "High" in the configured currencies becomes an event: ±pre/post minutes, USD blocks every symbol
("*"), EUR blocks EURUSD, JPY blocks USDJPY (config/news_sync.json). Red-folder entries without a usable time
(Tentative / All Day / date only / 00:00 ET) become warnings, shown in the Co-Pilot, not blocks.
config/news_blackout_manual.json events are merged in on every sync and never written by it.
valid_through = the fetched week's Friday 23:59 UTC; after it the Co-Pilot refuses new entries until a sync.
A denied / 429 / HTML / malformed response never touches the cached file; a good one is schema-checked and
written atomically (tmp -> os.replace). Every network attempt is recorded first in data/news_sync_meta.json:
no request within COOLDOWN_S of the previous attempt, whoever starts it (restart, button, cron).
Schedule (dashboard background task; cron / launchd can call the CLI): at startup only if the cache is missing,
older than 12 h or expired; then every 24 h, on Sundays after 06:00 UTC (FF's week rollover), and hourly while
the cache is expired.
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import CONFIG_DIR
from .news import load_news

log = logging.getLogger("msle.news_sync")
ROOT = CONFIG_DIR.parent
URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
UA = "Mozilla/5.0 (compatible; msle-news-sync/1.0)"
TIMEOUT_S = 20
COOLDOWN_S = 600
STARTUP_STALE_S = 12 * 3600
DAILY_S = 24 * 3600
EXPIRED_RETRY_S = 3600
CHECK_EVERY_S = 300
SUNDAY_ROLLOVER_UTC = 6
ET = ZoneInfo("America/New_York")
DEFAULTS = {"url": URL, "impact": ["High"], "currencies": ["USD", "EUR", "JPY"], "pre_minutes": 5, "post_minutes": 5,
            "currency_symbols": {"USD": ["*"], "EUR": ["EURUSD.pro"], "JPY": ["USDJPY.pro"]}}
NO_TIME = {"tentative", "all day", "all-day", "day"}


class SyncError(Exception):
    pass


class Cooldown(SyncError):
    pass


def paths(config_dir: Path = CONFIG_DIR, data_dir: Path | None = None) -> dict:
    data_dir = data_dir or Path(config_dir).parent / "data"
    return {"out": Path(config_dir) / "news_blackout.json", "manual": Path(config_dir) / "news_blackout_manual.json",
            "settings": Path(config_dir) / "news_sync.json", "meta": Path(data_dir) / "news_sync_meta.json"}


def settings(p: dict) -> dict:
    s = json.loads(p["settings"].read_text()) if p["settings"].exists() else {}
    return {**DEFAULTS, **s}


def read_meta(p: dict) -> dict:
    try:
        return json.loads(p["meta"].read_text())
    except (FileNotFoundError, ValueError):
        return {}


def write_json_atomic(path: Path, doc: dict, check=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    try:
        if check:
            check(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ---- fetch + parse ---------------------------------------------------------------------------------------------
def fetch(url: str = URL) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise SyncError(f"HTTP {e.code}" + (" (rate limited)" if e.code == 429 else "")) from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise SyncError(f"network: {type(e).__name__}: {getattr(e, 'reason', e)}") from e


def decode(raw: bytes) -> list[dict]:
    text = raw.decode("utf-8", "replace").strip()
    if "request denied" in text[:2000].lower() or text[:1] == "<":
        raise SyncError("feed returned an HTML / Request Denied page, not JSON")
    try:
        rows = json.loads(text)
    except ValueError as e:
        raise SyncError(f"feed is not valid JSON: {e}") from e
    if not isinstance(rows, list) or not rows:
        raise SyncError("feed JSON is not a non-empty list")
    need = {"title", "country", "date", "impact"}
    if bad := [r for r in rows if not isinstance(r, dict) or not need <= set(r)]:
        raise SyncError(f"feed rows missing {sorted(need)}: e.g. {str(bad[0])[:120]}")
    return rows


def parse(rows: list[dict], cfg: dict) -> dict:
    """Red-folder events in the configured currencies -> events / warnings / the week's valid_through."""
    events, warnings, days = [], [], []
    for r in rows:
        try:
            t = datetime.fromisoformat(str(r["date"]).replace("Z", "+00:00"))
            days.append((t if t.tzinfo else t.replace(tzinfo=ET)).astimezone(ET).date())
        except ValueError:
            t = None
        cur, imp = str(r["country"]).upper(), str(r["impact"])
        if imp not in cfg["impact"] or cur not in cfg["currencies"]:
            continue
        name = f"{cur} {r['title']}"
        tm = str(r.get("time", "")).strip().lower()
        if t is None or t.tzinfo is None or "T" not in str(r["date"]) or tm in NO_TIME \
                or t.astimezone(ET).time().isoformat() == "00:00:00":
            why = r.get("time") or ("date only / 00:00 ET" if t is not None else "unparseable date")
            warnings.append({"text": f"red-folder {name} ({r['date']}): {why}; no time, not blocked, check it by hand",
                             "currency": cur, "date": str(r["date"])[:10]})
            continue
        events.append({"utc": t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "name": name, "currency": cur,
                       "symbols": cfg["currency_symbols"].get(cur, ["*"]), "source": "forexfactory"})
    if not days:
        raise SyncError("no parseable dates in the feed")
    first = min(days)
    sunday = first - timedelta(days=(first.weekday() + 1) % 7)             # FF weeks run Sunday .. Saturday
    friday = sunday + timedelta(days=5)
    return {"events": events, "warnings": warnings,
            "valid_through": datetime(friday.year, friday.month, friday.day, 23, 59, tzinfo=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "week": f"{sunday} .. {sunday + timedelta(days=6)}"}


def build(parsed: dict, manual: dict, cfg: dict, now: datetime) -> dict:
    man = [{**e, "symbols": e.get("symbols") or ["*"], "source": "manual"} for e in manual.get("events", [])]
    ev = sorted(parsed["events"] + man, key=lambda e: e["utc"])
    return {"source": f"{cfg['url']} (impact {'/'.join(cfg['impact'])}, {'/'.join(cfg['currencies'])}) + "
                      "config/news_blackout_manual.json",
            "synced_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "week": parsed["week"],
            "valid_through": parsed["valid_through"], "valid_until": parsed["valid_through"][:10],
            "minutes_before": cfg["pre_minutes"], "minutes_after": cfg["post_minutes"], "flatten": False,
            "flatten_lead_min": 2, "events": ev, "warnings": parsed["warnings"]}


# ---- sync ------------------------------------------------------------------------------------------------------
def cooldown_left(meta: dict, now: datetime) -> float:
    last = meta.get("last_attempt_utc")
    return max(0.0, COOLDOWN_S - (now - datetime.fromisoformat(last)).total_seconds()) if last else 0.0


def sync(p: dict | None = None, now: datetime | None = None, fetcher=fetch) -> dict:
    """One network sync. Raises Cooldown inside the cooldown, SyncError on a bad response (cache untouched)."""
    p = p or paths()
    now = now or datetime.now(UTC)
    meta = read_meta(p)
    if (left := cooldown_left(meta, now)) > 0:
        raise Cooldown(f"cooldown: next request allowed in {left / 60:.1f} min")
    cfg = settings(p)
    meta["last_attempt_utc"] = now.isoformat()
    write_json_atomic(p["meta"], meta)                                      # recorded before the request goes out
    try:
        rows = decode(fetcher(cfg["url"]))
        parsed = parse(rows, cfg)
        manual = json.loads(p["manual"].read_text()) if p["manual"].exists() else {}
        doc = build(parsed, manual, cfg, now)
        write_json_atomic(p["out"], doc, check=load_news)                   # schema + loader check before replace
    except Exception as e:
        meta.update(last_error=f"{now:%Y-%m-%d %H:%M} UTC {type(e).__name__}: {e}", last_result="error")
        write_json_atomic(p["meta"], meta)
        raise e if isinstance(e, SyncError) else SyncError(str(e)) from e
    meta.update(last_success_utc=now.isoformat(), last_error=None, last_result="ok", week=parsed["week"],
                valid_through=doc["valid_through"], events=len(doc["events"]), warnings=len(doc["warnings"]),
                ff_events=len(parsed["events"]), feed_rows=len(rows))
    write_json_atomic(p["meta"], meta)
    return {"ok": True, **{k: meta[k] for k in ("week", "valid_through", "events", "warnings", "ff_events", "feed_rows")},
            "red_folder": parsed["events"], "warning_list": parsed["warnings"]}


def remerge(p: dict | None = None, now: datetime | None = None) -> dict:
    """Rebuild news_blackout.json from its cached ForexFactory events + the current manual file and settings, with no
    network request (after a dashboard edit of news_blackout_manual.json / news_sync.json). Dropping a currency drops
    its cached events; adding one needs a real sync."""
    p = p or paths()
    now = now or datetime.now(UTC)
    cfg = settings(p)
    cur = json.loads(p["out"].read_text())
    ff = [{**e, "symbols": cfg["currency_symbols"].get(e.get("currency"), e.get("symbols") or ["*"])}
          for e in cur.get("events", []) if e.get("source") != "manual" and e.get("currency", "USD") in cfg["currencies"]]
    parsed = {"events": ff, "week": cur.get("week"), "warnings": cur.get("warnings", []),
              "valid_through": cur.get("valid_through") or f"{cur['valid_until']}T23:59:00Z"}
    manual = json.loads(p["manual"].read_text()) if p["manual"].exists() else {}
    doc = build(parsed, manual, cfg, now) | {"synced_utc": cur.get("synced_utc")}
    write_json_atomic(p["out"], doc, check=load_news)
    return {"events": len(doc["events"]), "ff_events": len(ff), "manual": len(manual.get("events", []))}


def next_auto(p: dict, now: datetime) -> datetime | None:
    """When the background task will next sync by itself (the cooldown may push it a little later)."""
    meta = read_meta(p)
    try:
        cal = load_news(p["out"])
    except Exception:                                                       # noqa: BLE001
        return now
    if now > cal.through:
        last = meta.get("last_attempt_utc")
        return max(now, datetime.fromisoformat(last) + timedelta(seconds=EXPIRED_RETRY_S)) if last else now
    if due(p, now):
        return now
    daily = datetime.fromisoformat(meta["last_success_utc"]) + timedelta(seconds=DAILY_S)
    sunday = (now + timedelta(days=(6 - now.weekday()) % 7)).replace(hour=SUNDAY_ROLLOVER_UTC, minute=0, second=0,
                                                                      microsecond=0)
    if sunday <= now:
        sunday += timedelta(days=7)
    return max(now, min(daily, sunday))


def due(p: dict, now: datetime, startup: bool = False) -> str | None:
    """Why a sync is due now (None = not due). The cooldown is checked separately, by sync()."""
    meta = read_meta(p)
    try:
        cal = load_news(p["out"])
    except Exception:                                                       # noqa: BLE001
        return "no valid cached calendar"
    if now > cal.through:
        last = meta.get("last_attempt_utc")
        if startup or not last or (now - datetime.fromisoformat(last)).total_seconds() >= EXPIRED_RETRY_S:
            return "cached calendar expired"
        return None
    last_ok = meta.get("last_success_utc")
    if not last_ok:
        return "never synced"
    age = (now - datetime.fromisoformat(last_ok)).total_seconds()
    if age >= (STARTUP_STALE_S if startup else DAILY_S):
        return f"last sync {age / 3600:.0f} h ago"
    roll = (now - timedelta(days=(now.weekday() + 1) % 7)).replace(hour=SUNDAY_ROLLOVER_UTC, minute=0, second=0,
                                                                  microsecond=0)
    if roll <= now and datetime.fromisoformat(last_ok) < roll:
        return "Sunday week rollover"
    return None


def status(p: dict | None = None, now: datetime | None = None) -> dict:
    p = p or paths()
    now = now or datetime.now(UTC)
    meta = read_meta(p)
    try:
        cal = load_news(p["out"])
        cache = {"valid_through": cal.through.isoformat(), "expired": now > cal.through, "events": len(cal.events),
                 "warnings": list(cal.warnings)}
    except Exception as e:                                                  # noqa: BLE001
        cache = {"error": f"{type(e).__name__}: {e}", "expired": True}
    nxt = next_auto(p, now)
    return {"meta": meta, "cache": cache, "cooldown_s": cooldown_left(meta, now), "due": due(p, now),
            "next_auto_utc": nxt.isoformat() if nxt else None}


async def run_forever(p: dict | None = None, fetcher=fetch, check_every_s: float = CHECK_EVERY_S) -> None:
    """Dashboard background task. Never raises; every failure is logged and the cached file kept."""
    p = p or paths()
    startup = True
    while True:
        try:
            why = due(p, datetime.now(UTC), startup=startup)
            if why:
                r = await asyncio.to_thread(sync, p, None, fetcher)
                log.warning("news sync (%s): %s red-folder events, valid through %s", why, r["ff_events"], r["valid_through"])
        except Cooldown as e:
            log.info("news sync deferred: %s", e)
        except Exception as e:                                              # noqa: BLE001
            log.warning("news sync failed, cached calendar kept: %s", e)
        startup = False
        await asyncio.sleep(check_every_s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="sync even if not due (the cooldown still applies)")
    ap.add_argument("--status", action="store_true", help="print the cached state, no network")
    args = ap.parse_args(argv)
    p, now = paths(), datetime.now(UTC)
    if args.status:
        print(json.dumps(status(p, now), indent=2))
        return 0
    why = due(p, now) or ("forced" if args.force else None)
    if not why:
        print(f"not due (cached calendar valid through {status(p, now)['cache'].get('valid_through')}); use --force")
        return 0
    try:
        r = sync(p, now)
    except SyncError as e:
        print(f"SYNC FAILED ({why}): {e}\ncached {p['out']} left unchanged")
        return 2 if isinstance(e, Cooldown) else 1
    print(f"synced ({why}): FF week {r['week']}, {r['feed_rows']} feed rows -> {r['ff_events']} red-folder events "
          f"+ manual = {r['events']} events, valid through {r['valid_through']}")
    for e in r["red_folder"]:
        t = datetime.fromisoformat(e["utc"].replace("Z", "+00:00"))
        print(f"  {e['utc']}  ({t.astimezone(ET):%a %b %d %H:%M} ET)  {e['name']}  blocks {', '.join(e['symbols'])}")
    for w in r["warning_list"]:
        print(f"  WARNING {w['text']}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
