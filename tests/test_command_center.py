"""Command Center: UI saves are validated, atomic, hot (the next co-pilot pass uses them) and survive a backend
restart; manual news edits re-merge the calendar with no network request; the MQL5 file feed is a read-only LIVE feed
whose fills / closes / skips persist (journal + data/live_state.json) and feed the #7 monitor and the shadow log;
nothing anywhere can place an order."""
import inspect
import json
import re
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from msle import copilot as cp
from msle import news_sync
from msle.config import CONFIG_DIR
from msle.dashboard import api
from msle.dashboard.api import create_app
from msle.dashboard.config_manager import ConfigManager
from msle.journal import Journal

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2027, 1, 5, 14, 0, tzinfo=UTC).timestamp()                  # Tue, market open
OFFSET = 7200                                                               # broker server = UTC+2


def export(folder: Path, now=NOW, written=None, tick=None):
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(now - 3 * 86400, now, 60) + OFFSET
    px = 1.04 + np.cumsum(np.random.default_rng(0).normal(0, 1e-5, len(t)))
    rows = [f"{int(a)},{p:.5f},{p + 2e-5:.5f},{p - 2e-5:.5f},{p:.5f},12,8" for a, p in zip(t, px)]
    (folder / "msle_bars_EURUSD.pro.csv").write_text("\n".join(rows) + "\n")
    (folder / "msle_quotes.csv").write_text(
        f"A,2507.25,2503.10,{int(written or now)},{OFFSET}\n"
        f"Q,EURUSD.pro,{px[-1]:.5f},{px[-1] + 8e-5:.5f},{int((tick or now) + OFFSET)},0.00001\n")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    cfg_dir = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, cfg_dir)
    (tmp_path / "data").mkdir()
    files = tmp_path / "MQL5" / "Files"
    export(files)
    monkeypatch.setenv("MSLE_SHADOW_LOG", str(tmp_path / "shadow.jsonl"))
    monkeypatch.delenv("MSLE_COPILOT_FEED", raising=False)
    clock = {"t": NOW}

    def boot(feed="file"):
        app = create_app(str(tmp_path / "data" / "msle.sqlite"), tmp_path / "trades", tmp_path / "m1", cfg_dir,
                         ConfigManager(cfg_dir, tmp_path / "hist", tmp_path / "audit.jsonl"), wall=lambda: clock["t"],
                         allowed_hosts=("testserver",), feed=feed, mt5_files=files)
        return TestClient(app)
    return {"boot": boot, "cfg": cfg_dir, "tmp": tmp_path, "files": files, "clock": clock,
            "journal": str(tmp_path / "data" / "msle.sqlite")}


def put(c, name, doc):
    r = c.put(f"/api/config/{name}/apply", json={"doc": doc, "reason": "test"})
    assert r.status_code == 200, r.text
    return r.json()


def test_every_ui_save_is_atomic_hot_and_survives_a_restart(rig, monkeypatch):
    c = rig["boot"]()
    monkeypatch.setattr(news_sync, "fetch", lambda *a, **k: pytest.fail("a UI save must not hit the network"))
    prof = c.get("/api/config/account_profile").json()
    put(c, "account_profile", {**prof, "balance": 2600.0, "pause_new_tickets": True, "daily_profit_cap_usd": 15.0})
    assert c.get("/api/copilot").json()["profile"]["pause_new_tickets"] is True          # hot: the next pass reads it
    strats = c.get("/api/config/strategies").json()
    strats["strategies"]["usdjpy_lon_trend_mom"]["risk_pct"] = 0.2
    put(c, "strategies", strats)
    ns = c.get("/api/config/news_sync").json()
    r = put(c, "news_sync", {**ns, "pre_minutes": 7, "post_minutes": 9})
    assert "remerged" in r and json.loads((rig["cfg"] / "news_blackout.json").read_text())["minutes_before"] == 7
    man = c.get("/api/config/news_manual").json()
    ev = {"utc": "2027-01-06T19:00:00Z", "name": "Test manual block", "symbols": ["USDJPY.pro"]}
    r = put(c, "news_manual", {**man, "events": man["events"] + [ev]})
    cal = json.loads((rig["cfg"] / "news_blackout.json").read_text())
    assert r["remerged"]["manual"] == len(man["events"]) + 1
    assert any(e["name"] == "Test manual block" and e["source"] == "manual" for e in cal["events"])
    assert not list(rig["cfg"].glob("*.tmp")) and not list(rig["cfg"].glob(".*.tmp"))  # no torn temp files left
    c2 = rig["boot"]()                                                                   # simulated restart
    assert c2.get("/api/config/account_profile").json()["balance"] == 2600.0
    assert c2.get("/api/config/strategies").json()["strategies"]["usdjpy_lon_trend_mom"]["risk_pct"] == 0.2
    assert c2.get("/api/config/news_sync").json()["pre_minutes"] == 7
    n = c2.get("/api/news").json()
    assert any(e["name"] == "Test manual block" for e in n["manual"]["events"]) and n["status"]["next_auto_utc"]
    put(c2, "news_manual", man)                                                          # delete it again
    assert not any(e["name"] == "Test manual block" for e in json.loads((rig["cfg"] / "news_blackout.json").read_text())["events"])


def test_invalid_saves_are_refused_and_nothing_is_written(rig):
    c = rig["boot"]()
    before = (rig["cfg"] / "account_profile.json").read_text()
    prof = c.get("/api/config/account_profile").json()
    assert c.put("/api/config/account_profile/apply", json={"doc": {**prof, "execution_mode": "auto"}}).status_code == 422
    assert c.put("/api/config/account_profile/apply", json={"doc": {**prof, "balance": -1}}).status_code == 422
    ns = c.get("/api/config/news_sync").json()
    assert c.put("/api/config/news_sync/apply", json={"doc": {**ns, "url": "https://evil.example/x.json"}}).status_code == 422
    assert c.put("/api/config/news_manual/apply", json={"doc": {"events": [{"utc": "2027-01-06 19:00"}]}}).status_code == 422
    assert (rig["cfg"] / "account_profile.json").read_text() == before


def test_pause_switch_blocks_every_new_ticket_hard():
    acct = cp.account(cp.AccountProfile(), [], {}, NOW)
    sig = {"strategy": "eurusd_fade_short", "symbol": "EURUSD.pro", "action": "enter", "side": -1, "entry": 1.04,
           "stop": 1.0405, "stop_dist": 5e-4, "t_signal": int(NOW), "act_by_utc": NOW + 600, "exit_utc": NOW + 3600}
    p = cp.load_strategies().strategies["eurusd_fade_short"]
    q = {"bid": 1.04, "ask": 1.04008}
    assert cp.ticket(sig, p, cp.AccountProfile(), acct, q, None, [], NOW)["approved"]
    t = cp.ticket(sig, p, cp.AccountProfile(pause_new_tickets=True), acct, q, None, [], NOW)
    assert not t["approved"] and t["checks"][0]["name"] == "new tickets" and not t["checks"][0]["ok"]


def test_suggested_tp_is_the_profit_cap_room_only_when_flat():
    prof = cp.AccountProfile(daily_profit_cap_usd=14.5)
    t = {"action": "enter", "lots": 0.05, "contract_size": 100000.0, "symbol": "EURUSD.pro", "entry": 1.04, "side": -1}
    acct = {"open_positions": 0, "today_profit": 4.5}
    s = cp.suggest_tp(t, prof, acct)
    assert s["room_usd"] == pytest.approx(10.0) and s["price"] == pytest.approx(1.04 - 10 / 5000)
    assert cp.suggest_tp(t, prof, {**acct, "open_positions": 1})["price"] is None
    assert cp.suggest_tp(t, prof, {**acct, "today_profit": 20})["price"] is None
    assert cp.suggest_tp(t, cp.AccountProfile(daily_profit_cap_usd=0), acct) is None


def test_file_feed_is_live_read_only_and_converts_server_time(rig):
    f = cp.FileFeed(rig["files"], lambda: NOW)
    b = f.bars("EURUSD.pro")
    assert b["ts"][-1] == NOW - 60 and np.allclose(b["ask_c"] - b["bid_c"], 8e-5)      # server time - offset = UTC
    assert f.account() == {"balance": 2507.25, "equity": 2503.10} and f.quote("EURUSD.pro")["ask"] > f.quote("EURUSD.pro")["bid"]
    assert f.bars("XAUUSD.pro") is None and f.status()["tick_age_s"] == 0
    assert not any("order" in a.lower() for a in dir(f) if not a.startswith("__"))
    c = rig["boot"]()
    s = c.get("/api/copilot").json()
    assert s["feed"] == "file" and s["feed_status"]["mode"] == "LIVE" and s["feed_status"]["level"] == "good"
    assert s["account"]["source"] == "mt5" and s["account"]["balance"] == 2507.25
    rig["clock"]["t"] = NOW + 120                                                       # exporter stopped writing
    assert c.get("/api/copilot").json()["feed_status"]["level"] == "bad"
    auto = rig["boot"]("auto").get("/api/copilot").json()                              # auto on macOS: the export file
    assert auto["feed"] == ("mt5" if api.sys.platform == "win32" else "file")


def test_stale_feed_on_the_weekend_is_market_closed_not_an_alarm(rig):
    sat = datetime(2027, 1, 9, 12, tzinfo=UTC).timestamp()
    export(rig["files"], now=sat, written=sat, tick=sat - 86400)
    rig["clock"]["t"] = sat
    fs = rig["boot"]().get("/api/copilot").json()["feed_status"]
    assert fs["stale"] is False and fs["detail"] == "market closed (weekend)"


def test_auto_without_an_export_falls_back_to_replay_and_says_why(rig):
    shutil.rmtree(rig["files"])
    if api.sys.platform == "win32":
        pytest.skip("Windows auto prefers the MetaTrader5 package")
    s = rig["boot"]("auto").get("/api/copilot").json()
    assert s["feed"] == "replay" and s["feed_status"]["mode"] == "REPLAY" and "not found" in s["feed_status"]["detail"]


def ticket(j, sid="usdjpy_lon_trend_mom", sym="USDJPY.pro", side=1, entry=157.0, stop=156.8, t0=NOW):
    t = {"id": f"{sid}:{int(t0)}:enter", "strategy": sid, "symbol": sym, "action": "enter", "side": side, "entry": entry,
         "stop": stop, "stop_dist": abs(entry - stop), "lots": 0.1, "contract_size": 100000.0, "t_signal": int(t0),
         "act_by_utc": t0 + 600, "exit_utc": t0 + 3600}
    j.log(datetime.fromtimestamp(t0, UTC), "copilot_ticket", ticket_id=t["id"], ticket=t)
    return t


def test_fill_close_skip_persist_across_restart_and_feed_the_watchers(rig):
    c = rig["boot"]()
    j = Journal(rig["journal"])
    a, b = ticket(j), ticket(j, sid="eurusd_fade_short", sym="EURUSD.pro", side=-1, entry=1.04, stop=1.0405, t0=NOW - 60)
    assert c.post("/api/copilot/fill", json={"ticket_id": a["id"], "lots": 0.1, "entry": 157.0, "spread_pts": 14}).status_code == 200
    state = json.loads((rig["tmp"] / "data" / "live_state.json").read_text())
    assert [p["ticket_id"] for p in state["open_positions"]] == [a["id"]] and state["cooldowns"][0]["symbol"] == "USDJPY.pro"
    assert c.post("/api/copilot/skip", json={"ticket_id": b["id"], "reason": "ISM day"}).status_code == 200
    assert c.post("/api/copilot/skip", json={"ticket_id": b["id"]}).status_code == 409
    assert c.post("/api/copilot/fill", json={"ticket_id": b["id"], "lots": 0.1, "entry": 1.04}).status_code == 409
    c2 = rig["boot"]()                                                                   # restart: position still open
    assert list(c2.get("/api/copilot").json()["open"]) == [a["id"]]
    r = c2.post("/api/copilot/close", json={"ticket_id": a["id"], "exit": 156.8, "pnl_usd": -13.2}).json()
    assert r["pnl"] == -13.2 and r["r"] == pytest.approx(-13.2 / (0.2 * 0.1 * 100000 / 156.8))
    s = c2.get("/api/copilot").json()
    assert s["open"] == {} and s["watch"]["jpy7"]["trades"] == 1 and s["watch"]["jpy7"]["cum_r"] == pytest.approx(r["r"])
    state = json.loads((rig["tmp"] / "data" / "live_state.json").read_text())
    assert state["open_positions"] == [] and state["today_closed_pnl"] == -13.2 and state["skipped"] == [b["id"]]
    out = [json.loads(x) for x in (rig["tmp"] / "shadow.jsonl").read_text().splitlines()]
    assert out[-1] == {**out[-1], "kind": "outcome", "ticket_id": a["id"], "pnl_usd": -13.2}
    assert c2.get("/api/copilot").json()["watch"]["shadow"]["goal"] == 200


def test_jpy7_monitor_flags_the_minus_8r_rule(rig):
    c = rig["boot"]()
    j = Journal(rig["journal"])
    for k in range(9):
        t = ticket(j, t0=NOW - 86400 * (k + 1))
        j.log(datetime.fromtimestamp(t["t_signal"], UTC), "copilot_fill", ticket_id=t["id"], strategy=t["strategy"],
              symbol=t["symbol"], side=1, lots=0.1, entry=157.0, stop=156.8, contract_size=100000.0)
        j.log(datetime.fromtimestamp(t["t_signal"] + 600, UTC), "copilot_close", ticket_id=t["id"], exit=156.8, pnl=-12.0, r=-1.0)
    w = c.get("/api/copilot").json()["watch"]["jpy7"]
    assert w["cum_r"] == -9.0 and w["breached"] and w["threshold_r"] == -8.0


def test_native_notification_passes_text_as_argv_never_as_code(rig, monkeypatch):
    seen = {}

    class R:
        returncode, stderr = 0, ""
    monkeypatch.setattr(api.subprocess, "run", lambda argv, **k: seen.setdefault("argv", argv) and R())
    monkeypatch.setattr(api.sys, "platform", "darwin")
    evil = '" & do shell script "rm -rf ~" & "'
    assert rig["boot"]().post("/api/notify", json={"title": "APPROVED", "body": evil}).json()["ok"]
    assert seen["argv"][0] == "osascript" and seen["argv"][-1] == evil and all(evil not in a for a in seen["argv"][:-1])


def test_zero_order_placement_anywhere():
    for mod in (cp, api):
        src = inspect.getsource(mod)
        assert "order_send" not in src and "order_check" not in src and "OrderSend" not in src
    mq = (ROOT / "mql5" / "MSLE_Export.mq5").read_text()
    code = re.sub(r"//.*", "", mq)
    assert "#property indicator_chart_window" in code
    for banned in ("OrderSend", "OrderSendAsync", "CTrade", "Trade.mqh", "PositionClose", "OrderCheck", "TRADE_ACTION"):
        assert banned not in code, banned
    assert json.loads((CONFIG_DIR / "account_profile.json").read_text())["execution_mode"] == "copilot_alert_only"
