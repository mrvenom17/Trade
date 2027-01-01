"""msle.news_sync: red-folder parsing, currency -> symbol blocking, fail-closed on denied / 429 / HTML / malformed
feeds (the cached calendar is never clobbered), Tentative / All Day warnings, the cooldown, atomic writes, the
schedule. No network: every test passes a fake fetcher."""
import json
import os
from datetime import UTC, datetime, timedelta

import pytest

from msle import copilot as cp
from msle import news_sync as ns
from msle.news import load_news

NOW = datetime(2027, 1, 3, 7, 0, tzinfo=UTC)                  # Sunday, after the 06:00 UTC rollover
FEED = [
    {"title": "ISM Manufacturing PMI", "country": "USD", "date": "2027-01-05T10:00:00-05:00", "impact": "High",
     "forecast": "", "previous": ""},
    {"title": "JOLTS Job Openings", "country": "USD", "date": "2027-01-05T10:00:00-05:00", "impact": "High",
     "forecast": "", "previous": ""},
    {"title": "German Prelim CPI m/m", "country": "EUR", "date": "2027-01-06T08:00:00-05:00", "impact": "High",
     "forecast": "", "previous": ""},
    {"title": "Tokyo Core CPI y/y", "country": "JPY", "date": "2027-01-07T18:30:00-05:00", "impact": "High",
     "forecast": "", "previous": ""},
    {"title": "Non-Farm Employment Change", "country": "USD", "date": "2027-01-08T08:30:00-05:00", "impact": "High",
     "forecast": "", "previous": ""},
    {"title": "Unemployment Claims", "country": "USD", "date": "2027-01-07T08:30:00-05:00", "impact": "Medium",
     "forecast": "", "previous": ""},
    {"title": "Retail Sales m/m", "country": "GBP", "date": "2027-01-07T02:00:00-05:00", "impact": "High",
     "forecast": "", "previous": ""},
    {"title": "Bank Holiday", "country": "JPY", "date": "2027-01-04T00:00:00-05:00", "impact": "Holiday",
     "forecast": "", "previous": ""},
    {"title": "FOMC Member Speaks", "country": "USD", "date": "2027-01-06T00:00:00-05:00", "impact": "High",
     "forecast": "", "previous": ""},
    {"title": "ECB President Speaks", "country": "EUR", "date": "2027-01-06", "impact": "High", "time": "Tentative",
     "forecast": "", "previous": ""},
    {"title": "Week start", "country": "CNY", "date": "2027-01-03T20:00:00-05:00", "impact": "Low",
     "forecast": "", "previous": ""}]
MANUAL = {"events": [{"utc": "2027-01-06T19:00:00Z", "name": "FOMC Minutes (manual)", "symbols": ["*"]}]}


@pytest.fixture
def P(tmp_path):
    p = ns.paths(tmp_path / "config", tmp_path / "data")
    p["out"].parent.mkdir()
    p["manual"].write_text(json.dumps(MANUAL))
    return p


def ok_fetch(url):
    return json.dumps(FEED).encode()


def test_red_folder_only_mapped_to_symbols_with_manual_merged(P):
    r = ns.sync(P, NOW, ok_fetch)
    cal = load_news(P["out"])
    names = [e[1] for e in cal.events]
    assert r["ff_events"] == 5 and len(names) == 6 and "FOMC Minutes (manual)" in names
    assert not any("Claims" in n or "GBP" in n or "Holiday" in n for n in names)        # Medium / GBP / holiday out
    doc = json.loads(P["out"].read_text())
    ism = next(e for e in doc["events"] if "ISM" in e["name"])
    assert ism["utc"] == "2027-01-05T15:00:00Z" and ism["symbols"] == ["*"]            # 10:00 EST -> 15:00 UTC
    assert doc["valid_through"] == "2027-01-08T23:59:00Z" and doc["week"] == "2027-01-03 .. 2027-01-09"
    assert doc["minutes_before"] == doc["minutes_after"] == 5
    assert json.loads(P["manual"].read_text()) == MANUAL                               # never written by the sync


def test_eur_news_does_not_block_usdjpy_and_usd_blocks_everything(P):
    ns.sync(P, NOW, ok_fetch)
    cal = load_news(P["out"])
    eur = datetime(2027, 1, 6, 13, 0, tzinfo=UTC)                                      # German CPI 08:00 EST
    assert "German" in cal.blocked(eur, "EURUSD.pro") and cal.blocked(eur, "USDJPY.pro") is None
    assert cal.blocked(eur, "NAS100.pro") is None and cal.blocked(eur, "XAUUSD.pro") is None
    jpy = datetime(2027, 1, 7, 23, 32, tzinfo=UTC)
    assert "Tokyo" in cal.blocked(jpy, "USDJPY.pro") and cal.blocked(jpy, "EURUSD.pro") is None
    nfp = datetime(2027, 1, 8, 13, 26, tzinfo=UTC)
    assert all("Non-Farm" in cal.blocked(nfp, s) for s in ("XAUUSD.pro", "EURUSD.pro", "NAS100.pro", "USDJPY.pro"))
    assert cal.blocked(nfp - timedelta(minutes=2)) is None and cal.blocked(nfp + timedelta(minutes=9)) is None


def test_copilot_ticket_uses_the_per_symbol_block(P):
    from test_copilot_week1 import PROFILE, STRATS, Feed  # noqa: PLC0415
    ns.sync(P, NOW, ok_fetch)
    cal = load_news(P["out"])
    f = Feed(datetime(2027, 1, 5, 0, 56, tzinfo=UTC), 0.012)
    bust = cal.__class__(cal.events + ((datetime(2027, 1, 5, 0, 57, tzinfo=UTC), "EUR test", ("EURUSD.pro",)),),
                         cal.valid_until, cal.before, cal.after, warnings=cal.warnings, valid_through=cal.valid_through)
    t = next(x for x in cp.snapshot(PROFILE, STRATS, f, [], bust)["tickets"] if x["strategy"] == "gotobi_postfix_short")
    assert t["approved"]                                                               # EUR news: USDJPY not blocked
    usd = cal.__class__(cal.events + ((datetime(2027, 1, 5, 0, 57, tzinfo=UTC), "USD test", ("*",)),),
                        cal.valid_until, cal.before, cal.after, valid_through=cal.valid_through)
    t = next(x for x in cp.snapshot(PROFILE, STRATS, f, [], usd)["tickets"] if x["strategy"] == "gotobi_postfix_short")
    assert not t["approved"] and "USD test" in next(c["detail"] for c in t["checks"] if c["name"].startswith("news"))


def test_tentative_and_all_day_red_folder_become_visible_warnings(P):
    ns.sync(P, NOW, ok_fetch)
    cal = load_news(P["out"])
    assert len(cal.warnings) == 2
    assert any("ECB President" in w and "Tentative" in w for w in cal.warnings)
    assert any("FOMC Member" in w and "00:00 ET" in w for w in cal.warnings)
    from test_copilot_week1 import PROFILE, STRATS, Feed  # noqa: PLC0415
    snap = cp.snapshot(PROFILE, STRATS, Feed(datetime(2027, 1, 5, 0, 56, tzinfo=UTC), 0.012), [], cal)
    assert sum("ECB President" in e for e in snap["errors"]) == 1                      # banner, not a crash


@pytest.mark.parametrize("bad", [b"<html><body>Request Denied</body></html>", b"Request Denied", b"",
                                 b"{not json", b"[]", b'{"a": 1}', json.dumps([{"title": "x"}]).encode()])
def test_bad_responses_never_clobber_the_valid_cache(P, bad):
    ns.sync(P, NOW, ok_fetch)
    good = P["out"].read_bytes()
    with pytest.raises(ns.SyncError):
        ns.sync(P, NOW + timedelta(minutes=11), lambda url: bad)
    assert P["out"].read_bytes() == good
    meta = ns.read_meta(P)
    assert meta["last_result"] == "error" and meta["last_success_utc"] == NOW.isoformat()


def test_http_429_is_a_sync_error_and_keeps_the_cache(P, monkeypatch):
    import urllib.error  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415
    ns.sync(P, NOW, ok_fetch)
    good = P["out"].read_bytes()

    def deny(req, timeout):
        assert req.get_header("User-agent") == ns.UA and timeout == ns.TIMEOUT_S
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)
    monkeypatch.setattr(urllib.request, "urlopen", deny)
    with pytest.raises(ns.SyncError, match="429"):
        ns.sync(P, NOW + timedelta(minutes=11))
    assert P["out"].read_bytes() == good


def test_cooldown_blocks_a_second_request_within_10_minutes(P):
    calls = []

    def counting(url):
        calls.append(url)
        return ok_fetch(url)
    ns.sync(P, NOW, counting)
    for m in (0, 1, 9.9):
        with pytest.raises(ns.Cooldown):
            ns.sync(P, NOW + timedelta(minutes=m), counting)
    ns.sync(P, NOW + timedelta(minutes=10), counting)
    assert len(calls) == 2
    with pytest.raises(ns.Cooldown):                                                   # a failed attempt counts too
        ns.sync(P, NOW + timedelta(minutes=15), counting)


def test_atomic_write_keeps_the_old_file_when_validation_fails(P, monkeypatch):
    ns.sync(P, NOW, ok_fetch)
    good = P["out"].read_bytes()

    def boom(path):
        raise ValueError("schema check failed")
    with pytest.raises(ValueError):
        ns.write_json_atomic(P["out"], {"events": []}, check=boom)
    assert P["out"].read_bytes() == good and not list(P["out"].parent.glob("*.tmp"))
    replaced = []
    real = os.replace
    monkeypatch.setattr(ns.os, "replace", lambda a, b: (replaced.append((a, b)), real(a, b)))
    ns.sync(P, NOW + timedelta(minutes=11), ok_fetch)
    assert any(str(b) == str(P["out"]) and str(a).endswith(".tmp") for a, b in replaced)


def test_schedule_startup_daily_sunday_rollover_and_expired(P):
    assert ns.due(P, NOW, startup=True) == "no valid cached calendar"
    ns.sync(P, NOW, ok_fetch)
    assert ns.due(P, NOW + timedelta(hours=11), startup=True) is None
    assert ns.due(P, NOW + timedelta(hours=13), startup=True).startswith("last sync")
    assert ns.due(P, NOW + timedelta(hours=13)) is None                                # running: every 24 h
    assert ns.due(P, NOW + timedelta(hours=24)).startswith("last sync")
    sun = datetime(2027, 1, 10, 6, 30, tzinfo=UTC)
    assert ns.due(P, sun) == "cached calendar expired"                                  # valid through Fri 8th
    meta = ns.read_meta(P)
    meta.update(last_success_utc=datetime(2027, 1, 10, 5, 0, tzinfo=UTC).isoformat(),
                last_attempt_utc=datetime(2027, 1, 10, 5, 0, tzinfo=UTC).isoformat())
    P["meta"].write_text(json.dumps(meta))
    P["out"].write_text(P["out"].read_text().replace("2027-01-08T23:59:00Z", "2027-01-15T23:59:00Z"))
    assert ns.due(P, sun) == "Sunday week rollover"                                     # synced before 06:00


def test_expired_calendar_refuses_entries_and_shows_a_red_banner(P):
    from test_copilot_week1 import PROFILE, STRATS, Feed  # noqa: PLC0415
    ns.sync(P, NOW, ok_fetch)
    cal = load_news(P["out"])
    later = datetime(2027, 1, 12, 0, 56, tzinfo=UTC)                                    # Tue after, never re-synced
    assert "expired" in cal.blocked(later, "USDJPY.pro")
    snap = cp.snapshot(PROFILE, STRATS, Feed(later, 0.012), [], cal)
    assert any(e.startswith("NEWS CALENDAR EXPIRED") for e in snap["errors"])
    assert all(not t["approved"] for t in snap["tickets"])


def test_dashboard_sync_endpoint_and_status(env, monkeypatch):  # noqa: F811
    c = env["client"]
    monkeypatch.setattr(ns, "fetch", ok_fetch)
    monkeypatch.setattr(ns, "sync", lambda p: (_ for _ in ()).throw(ns.Cooldown("cooldown: next request allowed in 9.0 min")))
    assert c.post("/api/news/sync").status_code == 429
    assert "cooldown_s" in c.get("/api/news/sync").json()


from test_dashboard import env  # noqa: E402,F401  (fixture)


def test_background_task_syncs_at_startup_and_survives_a_dead_feed(P):
    import asyncio  # noqa: PLC0415

    async def run(fetcher, loops=2):
        task = asyncio.create_task(ns.run_forever(P, fetcher, check_every_s=0.01))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    def dead(url):
        raise ns.SyncError("network: URLError: offline")
    asyncio.run(run(dead))                                                  # no cache, feed down: no crash
    assert not P["out"].exists() and ns.read_meta(P)["last_result"] == "error"
    meta = ns.read_meta(P)
    meta["last_attempt_utc"] = (datetime.now(UTC) - timedelta(minutes=11)).isoformat()
    P["meta"].write_text(json.dumps(meta))
    calls = []
    asyncio.run(run(lambda url: calls.append(url) or ok_fetch(url)))
    assert len(calls) == 1 and load_news(P["out"]).events                  # one request, then the cooldown holds
