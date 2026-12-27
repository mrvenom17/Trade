import json
import shutil
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

import screen_kit as sk
from conftest import WIN, Rig, at
from msle.config import CONFIG_DIR
from msle.dashboard import research_bridge as rb
from msle.dashboard.api import create_app
from msle.dashboard.config_manager import ConfigManager
from msle.dashboard.ingest_monitor import IngestMonitor
from msle.engine import Engine
from msle.journal import Journal

T0 = int(datetime(2023, 3, 1, tzinfo=UTC).timestamp())


def trade_dir(tmp_path, n=150, seed=1):
    d = tmp_path / "trades"
    rng = np.random.default_rng(seed)
    for key, sym in (("a__xau", "XAUUSD"), ("b__eur", "EURUSD")):
        t_in = T0 + np.arange(n) * 86400 + (3600 if sym == "EURUSD" else 0)
        r = rng.normal(0.1, 1, n)
        sk.export_trades(key, key, sym, "test", t_in=t_in, t_out=t_in + 7200, side=rng.choice([-1, 1], n),
                         entry=np.full(n, 100.0), stop=np.full(n, 99.0), exit=100 + r, r=r, r_gross=r + 0.02,
                         cost_r=np.full(n, 0.02), R=np.ones(n), why=np.zeros(n), out=d)
    return d


@pytest.fixture
def env(tmp_path):
    cfg_dir = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, cfg_dir)
    data = tmp_path / "data"
    data.mkdir()
    ts = pl.datetime_range(datetime(2023, 3, 1, tzinfo=UTC), datetime(2023, 3, 2, tzinfo=UTC), "1m", eager=True)
    px = 1800 + np.cumsum(np.random.default_rng(3).normal(0, 0.1, len(ts)))
    pl.DataFrame({"ts": ts, **{f"bid_{x}": px for x in "ohlc"}, **{f"ask_{x}": px + 0.2 for x in "ohlc"},
                  "volume": np.ones(len(ts)), "spread": np.full(len(ts), 0.2)}).write_parquet(data / "xauusd_m1_2023.parquet")
    (data / "xauusd_m1_2025.parquet").write_bytes(b"sealed: must never be opened")
    clock = {"wall": time.time()}
    cfg = ConfigManager(cfg_dir, tmp_path / "hist", tmp_path / "audit.jsonl")
    app = create_app(str(tmp_path / "j.sqlite"), trade_dir(tmp_path), data, cfg_dir, cfg, wall=lambda: clock["wall"],
                     allowed_hosts=("testserver", "127.0.0.1", "localhost"))
    return {"client": TestClient(app), "tmp": tmp_path, "cfg": cfg_dir, "journal": str(tmp_path / "j.sqlite"),
            "clock": clock, "data": data}


# ---- config schema + atomic write ----------------------------------------------------------------
def test_config_updates_are_schema_validated_atomic_and_audited(env):
    c = env["client"]
    assert c.put("/api/config/risk_limits", json={"doc": {"risk_per_trade_pct": 5.0}}).status_code == 422
    assert c.put("/api/config/risk_limits", json={"doc": {"daily_loss_pct": 9}}).status_code == 422   # not editable
    assert c.put("/api/config/strategies", json={"doc": {"active": {"made_up": True}}}).status_code == 422
    news = json.loads((env["cfg"] / "news_blackout.json").read_text())
    bad = {**news, "events": [{"utc": "2027-01-08T13:30:00", "name": "no Z"}]}
    assert c.put("/api/config/news_blackout", json={"doc": bad}).status_code == 422
    before = (env["cfg"] / "risk_limits.json").read_text()
    r = c.put("/api/config/risk_limits", json={"doc": {"risk_per_trade_pct": 0.3}, "reason": "test"})
    assert r.status_code == 200 and r.json()["changed"] and "+  \"risk_per_trade_pct\": 0.3" in r.json()["diff"]
    after = json.loads((env["cfg"] / "risk_limits.json").read_text())
    assert after["risk_per_trade_pct"] == 0.3 and after["daily_loss_pct"] == json.loads(before)["daily_loss_pct"]
    assert (env["tmp"] / "hist").glob("risk_limits.*.json") and list((env["tmp"] / "hist").iterdir())[0].read_text() == before
    assert c.get("/api/config_audit").json()[0]["reason"] == "test"
    assert not list(env["cfg"].glob(".*.tmp"))
    ok = {**news, "valid_until": "2027-12-31", "events": [{"utc": "2027-01-08T13:30:00Z", "name": "US NFP"}]}
    assert c.put("/api/config/news_blackout", json={"doc": ok}).status_code == 200


# ---- sealed holdout --------------------------------------------------------------------------------
def test_2025_2026_holdout_is_refused_everywhere(env, tmp_path):
    c = env["client"]
    risk = {"a__xau": 0.25}
    assert c.post("/api/portfolio", json={"risk": risk, "end": "2025-03-01"}).status_code == 403
    assert c.post("/api/portfolio", json={"risk": risk, "start": "2026-01-02"}).status_code == 403
    t25 = int(datetime(2025, 1, 6, tzinfo=UTC).timestamp())
    assert c.get(f"/api/candles?symbol=XAUUSD&start={t25}&end={t25 + 3600}").status_code == 403
    assert c.get(f"/api/candles?symbol=XAUUSD&start={t25 - 1800}&end={t25 + 1800}").status_code == 403   # straddles
    with pytest.raises(rb.Sealed):
        rb.year_file("XAUUSD", 2026)
    with pytest.raises(AssertionError):                       # the export itself refuses 2025+ trades
        sk.export_trades("x", "x", "XAUUSD", "t", t_in=[t25], t_out=[t25 + 60], side=[1], entry=[1.0], stop=[0.5],
                         exit=[1.1], r=[0.2], r_gross=[0.2], cost_r=[0.0], R=[0.5], why=[0], out=tmp_path / "x")
    d = tmp_path / "sneaky"
    d.mkdir()
    (d / "s.csv").write_text(f"t_in,t_out,side,entry,stop,exit,r,r_gross,cost_r,R,why\n{t25},{t25 + 60},1,1,0.5,1.1,0.2,0.2,0,0.5,0\n")
    (d / "s.json").write_text(json.dumps({"key": "s", "label": "s", "symbol": "XAUUSD"}))
    with pytest.raises(rb.Sealed):
        rb.trades("s", d)
    inv = {(r["symbol"], r["year"]): r for r in IngestMonitor(env["data"]).inventory()}
    assert inv[("XAUUSD", 2025)]["sealed"] and "rows" not in inv[("XAUUSD", 2025)]        # never opened
    assert inv[("XAUUSD", 2023)]["kind"] == "BID+ASK" and inv[("XAUUSD", 2023)]["rows"] == 1441
    assert c.get("/api/trades/..%2F..%2Fetc").status_code == 404


# ---- engine controls --------------------------------------------------------------------------------
def test_reset_is_refused_while_the_heartbeat_is_fresh(env):
    c, clock = env["client"], env["clock"]
    j = Journal(env["journal"])
    j.save_state({"kill_reason": "test kill", "engine_heartbeat": clock["wall"] - 1})
    body = {"what": "kill", "confirm": "reset", "reason": "reviewed"}
    r = c.post("/api/control/reset", json=body)
    assert r.status_code == 409 and "alive" in r.json()["detail"]
    assert Journal(env["journal"]).load_state()["kill_reason"] == "test kill"
    assert c.post("/api/control/reset", json={**body, "confirm": "yes"}).status_code == 422
    clock["wall"] += 60                                                       # heartbeat now stale
    r = c.post("/api/control/reset", json=body)
    assert r.status_code == 200 and Journal(env["journal"]).load_state()["kill_reason"] is None
    assert Journal(env["journal"]).events("reset_kill")[-1]["reason"] == "dashboard: reviewed"


def test_kill_and_pause_reach_a_running_engine_through_the_journal(env):
    rig = Rig(env["journal"])
    eng = Engine(rig.mt5, rig.gk, rig.journal, None, 5, wall=lambda: env["clock"]["wall"])
    now = at(WIN, "09:00")
    rig.mt5.set_tick(2650.0, 2650.2, now)
    eng.start(now)
    c = env["client"]
    live = c.get("/api/live").json()
    assert live["status"] == "MOCK" and live["snapshot"]["equity"] == rig.mt5.account_info().equity
    assert c.post("/api/control/pause", json={"paused": True, "reason": "lunch"}).json()["via"].startswith("engine")
    eng.step(now)
    assert rig.gk.paused == "dashboard: lunch"
    d, _ = rig.gk.submit(rig.intent(now), now)
    assert not d.approved and "paused" in d.reason
    assert c.post("/api/control/kill", json={"confirm": "nope", "reason": "x"}).status_code == 422
    assert c.post("/api/control/kill", json={"confirm": "KILL", "reason": "manual stop"}).status_code == 200
    eng.step(now)
    assert rig.gk.kill_reason == "dashboard: manual stop" and rig.gk.state == "KILLED"


def test_kill_with_the_engine_stopped_is_persisted_for_its_next_start(env):
    env["clock"]["wall"] += 3600
    r = env["client"].post("/api/control/kill", json={"confirm": "KILL", "reason": "weekend"}).json()
    assert r["via"].startswith("journal state")
    rig = Rig(env["journal"])
    assert rig.gk.kill_reason == "dashboard: weekend"


# ---- payloads -----------------------------------------------------------------------------------------
def test_equity_monte_carlo_and_candle_payloads_are_valid_json(env):
    c = env["client"]
    st = c.get("/api/strategies").json()
    assert {s["key"] for s in st} == {"a__xau", "b__eur"}
    jid = c.post("/api/portfolio", json={"risk": {"a__xau": 0.25, "b__eur": 0.5}, "mc_iters": 500,
                                         "cost_mult": 1.5}).json()["job"]
    for _ in range(100):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] != "running":
            break
        time.sleep(0.05)
    assert j["status"] == "done", j
    res = json.loads(json.dumps(j["result"], allow_nan=False))                  # strict JSON, no NaN
    assert res["trades"] == 300 and len(res["mc"]["mdd"]) == 500 and set(res["mc"]["bands"]) == {"p5", "p25", "p50", "p75", "p95"} \
        and len(res["mc"]["paths"]) == 20 and len(res["mc"]["paths"][0]) == len(res["mc"]["step"])
    assert all(a["time"] < b["time"] for a, b in zip(res["equity"], res["equity"][1:]))
    mc = res["mc"]                                     # day-level bootstrap: one step per NY day, not per trade
    assert mc["unit"] == "day" and mc["trades"] == 300 and mc["days"] < 300 and mc["step"][-1] == mc["days"]
    assert len(res["correlation"]["corr"]) == 2 and res["monthly"]["years"] == [2023]
    assert res["per_strategy"]["a__xau"]["net_R"] == pytest.approx(
        np.mean(rb.trades("a__xau", env["tmp"] / "trades")["r"]) - 0.5 * 0.02)
    assert c.post("/api/portfolio", json={"risk": {"a__xau": 0.9}}).status_code == 422          # 0.10-0.50 only
    assert c.post("/api/portfolio", json={"risk": {"nope": 0.2}}).status_code == 404
    bars = c.get(f"/api/candles?symbol=XAUUSD&start={T0}&end={T0 + 3600}&tf=15").json()
    assert len(bars) == 4 and set(bars[0]) == {"time", "open", "high", "low", "close"} and bars[1]["time"] - bars[0]["time"] == 900
    rows = c.get("/api/trades/a__xau").json()["rows"]
    assert len(rows) == 150 and rows[0]["stop"] == 99.0


def test_local_only_guards(env):
    c = env["client"]
    assert c.get("/api/live", headers={"host": "evil.example"}).status_code == 400            # DNS rebinding
    r = c.post("/api/control/kill", json={"confirm": "KILL", "reason": "csrf"}, headers={"origin": "http://evil.example"})
    assert r.status_code == 403 and "kill_reason" not in Journal(env["journal"]).load_state()
    page = c.get("/").text
    assert "lightweight-charts@5" in page and "addSeries(LWC.CandlestickSeries" in c.get("/static/app.js").text


def test_ui_files_are_revalidated_not_served_stale(env):
    for path in ("/", "/static/app.js", "/static/style.css"):
        assert env["client"].get(path).headers["cache-control"] == "no-cache"
