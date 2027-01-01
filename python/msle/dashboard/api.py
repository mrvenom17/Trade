"""MSLE Mission Control: local FastAPI app (REST + WebSocket /ws/live). Started by `python -m msle.dashboard`,
bound to 127.0.0.1 only.

Safety model
  * Local only: 127.0.0.1 bind, Host header must be 127.0.0.1 / localhost (DNS-rebinding guard), writes and the
    WebSocket refuse a foreign Origin (cross-site guard); no CORS.
  * Kill / pause: a running engine gets a journal "operator" event that it acts on itself (msle.engine), so its
    own state writes never race ours; a stopped engine gets the persisted state directly (read at its start).
  * Resets: exactly `python -m msle.cli reset-kill / reset-daily-lock --yes` (same fresh-heartbeat refusal, no
    --force from the browser).
  * Research: 2025-2026 is refused everywhere (research_bridge.Sealed -> 403).
"""
import asyncio
import contextlib
import importlib.util
import io
import json
import logging
import math
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import cli
from .. import copilot as cp
from ..config import CONFIG_DIR
from ..journal import Journal
from .. import news_sync
from ..news import load_news
from . import research_bridge as rb
from .config_manager import ConfigManager
from .ingest_monitor import IngestMonitor

STATIC = Path(__file__).resolve().parent / "static"
NY, IST = ZoneInfo("America/New_York"), ZoneInfo("Asia/Kolkata")
FP_DAILY_PCT, FP_STATIC_PCT = 4.0, 12.0          # FundingPips limits shown next to the gatekeeper's own floors
HOSTS = ("127.0.0.1", "localhost")
ROOT = Path(__file__).resolve().parents[3]
MT5_FILES = (Path.home() / "Library" / "Application Support" / "net.metaquotes.wine.metatrader5" / "drive_c" / "Program Files"
             / "MetaTrader 5" / "MQL5" / "Files")                          # MT5 for macOS (Wine); else $MSLE_MT5_FILES
JPY7, JPY7_STOP_R = "usdjpy_lon_trend_mom", -8.0                           # README: switch #7 off at -8R live
SHADOW_GOAL, LIVE_FROM = 200, datetime(2027, 1, 1, tzinfo=UTC)
WRITER_STALE_S, TICK_STALE_S = 30, 180


def market_closed(t: datetime) -> bool:
    """FX / index weekend: Fri 17:00 ET to Sun 17:00 ET."""
    e = t.astimezone(NY)
    return e.weekday() == 5 or (e.weekday() == 4 and e.hour >= 17) or (e.weekday() == 6 and e.hour < 17)


def jsafe(o):
    """numpy / NaN-free JSON values."""
    if isinstance(o, dict):
        return {str(k): jsafe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsafe(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsafe(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PortfolioReq(Model):
    risk: Annotated[dict[str, Annotated[float, Field(ge=0.10, le=0.50)]], Field(min_length=1, max_length=20)]
    cost_mult: Annotated[float, Field(ge=0.0, le=5.0)] = 1.0
    start: date | None = None
    end: date | None = None
    mc_iters: Annotated[int, Field(ge=100, le=10_000)] = 10_000
    ruin_pct: Annotated[float, Field(ge=0.5, le=50.0)] = 8.0


Scalar = float | int | bool | str | None


class PropReq(Model):
    keys: Annotated[list[Annotated[str, Field(max_length=200)]], Field(min_length=1, max_length=20)]
    preset: Annotated[str, Field(max_length=80)] | None = None
    rules: Annotated[dict[str, Scalar | dict[str, dict[str, float]]], Field(max_length=60)] = {}
    risk: dict[str, Annotated[float, Field(gt=0, le=5)]] = {}
    start: date | None = None
    end: date | None = None


class BacktestReq(Model):
    strategy: Literal["pairs", "topdown"]
    target: Annotated[str, Field(pattern=r"^[A-Z0-9]{3,16}(/[A-Z0-9]{3,16})?$")]
    params: Annotated[dict[str, Scalar], Field(max_length=80)] = {}


class PauseReq(Model):
    paused: bool
    reason: Annotated[str, Field(min_length=3, max_length=200)]


class KillReq(Model):
    confirm: Literal["KILL"]
    reason: Annotated[str, Field(min_length=3, max_length=200)]


class ResetReq(Model):
    what: Literal["kill", "daily-lock"]
    confirm: Literal["reset"]
    reason: Annotated[str, Field(min_length=3, max_length=200)]


class ReplayReq(Model):
    utc: datetime | None = None
    reset_ledger: bool = False


class FillReq(Model):
    ticket_id: Annotated[str, Field(min_length=3, max_length=120)]
    lots: Annotated[float, Field(gt=0, le=100)]
    entry: Annotated[float, Field(gt=0)]
    stop: Annotated[float, Field(gt=0)] | None = None
    spread_pts: Annotated[float, Field(ge=0, le=100_000)] | None = None        # live spread seen in MT5 at the fill
    note: Annotated[str, Field(max_length=200)] = ""


class CloseReq(Model):
    ticket_id: Annotated[str, Field(min_length=3, max_length=120)]
    exit: Annotated[float, Field(gt=0)]
    pnl_usd: Annotated[float, Field(ge=-1e6, le=1e6)] | None = None            # MT5's realized P&L (commission incl.)
    note: Annotated[str, Field(max_length=200)] = ""


class SkipReq(Model):
    ticket_id: Annotated[str, Field(min_length=3, max_length=120)]
    reason: Annotated[str, Field(max_length=200)] = "skipped / missed"


class NotifyReq(Model):
    title: Annotated[str, Field(min_length=1, max_length=120)]
    body: Annotated[str, Field(max_length=300)] = ""


class ConfigReq(Model):
    doc: dict
    reason: Annotated[str, Field(max_length=200)] = ""


def create_app(journal: str | None = None, trades_dir: Path = rb.TRADES, data_dir: Path = rb.DATA,
               config_dir: Path = CONFIG_DIR, cfg: ConfigManager | None = None, wall=None,
               allowed_hosts=HOSTS, port: int = 8000, news_autosync: bool = False, feed: str = "replay",
               mt5_files: Path | None = None) -> FastAPI:
    """feed: replay (default, tests) | auto (python -m msle.dashboard: MetaTrader5 package on Windows, else the MQL5
    export files if present, else replay) | mt5 | file."""
    import time                                                               # noqa: PLC0415
    wall = wall or time.time
    jpath = journal or os.environ.get("MSLE_JOURNAL") or str(config_dir.parent / "data" / "msle.sqlite")
    cfg = cfg or ConfigManager(config_dir)
    jobs, ingest = rb.Jobs(), IngestMonitor(data_dir)
    origins = {f"http://{h}:{port}" for h in HOSTS}
    news_paths = news_sync.paths(config_dir)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(news_sync.run_forever(news_paths)) if news_autosync else None
        yield
        if task:
            task.cancel()

    app = FastAPI(title="MSLE Mission Control", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        o = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and o is not None and o not in origins:
            return JSONResponse({"detail": "cross-origin write refused"}, 403)
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-cache"    # revalidate (ETag) so a UI update shows on the next load
        return resp

    def J() -> Journal:
        return Journal(jpath)                     # a connection per call: sqlite objects stay on their thread

    def guarded(fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except rb.Sealed as e:
            raise HTTPException(403, str(e)) from e
        except KeyError as e:
            raise HTTPException(404, f"unknown: {e}") from e
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        except (ValueError, ValidationError) as e:
            raise HTTPException(422, str(e)) from e

    # ---- pages --------------------------------------------------------------------------
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    # ---- research -----------------------------------------------------------------------
    @app.get("/api/strategies")
    def strategies():
        return jsafe(rb.strategies(trades_dir))

    @app.get("/api/trades/{key}")
    def trade_rows(key: str):
        t = guarded(rb.trades, key, trades_dir)
        cols = [c for c in t if c != "meta"]
        return jsafe({"meta": t["meta"], "rows": [dict(zip(cols, v)) for v in zip(*(t[c] for c in cols))]})

    @app.get("/api/candles")
    def candles(symbol: str, start: int, end: int, tf: int = 5):
        return jsafe(guarded(rb.candles, symbol, start, end, tf, data_dir))

    @app.post("/api/portfolio")
    def run_portfolio(req: PortfolioReq):
        guarded(rb.check_open, req.start, req.end)
        for k in req.risk:
            guarded(rb.trades, k, trades_dir)                 # unknown or sealed -> refused before queueing
        jid = jobs.submit("portfolio", lambda: jsafe(rb.portfolio(req.risk, req.cost_mult, req.start, req.end,
                                                                  req.mc_iters, trades_dir, ruin_pct=req.ruin_pct)))
        return {"job": jid}

    # ---- prop-firm-agnostic simulator + strategy backtests (2020-2024 only) ------------------------------------
    @app.get("/api/prop/presets")
    def prop_presets():
        ps = rb.research("prop_sim")
        return jsafe({"defaults": ps.RULES, "presets": ps.PRESETS, "dd_modes": ps.DD_MODES, "loss_bases": ps.LOSS_BASES})

    @app.post("/api/prop/sim")
    def prop_sim(req: PropReq):
        guarded(rb.check_open, req.start, req.end)
        ps = rb.research("prop_sim")
        if req.preset is not None and req.preset not in ps.PRESETS:
            raise HTTPException(422, f"unknown preset {req.preset}")
        rules = guarded(ps.rules_of, req.rules, req.preset)
        for k in req.keys:
            guarded(rb.trades, k, trades_dir)                 # unknown or sealed -> refused before queueing
        ts = lambda d: int(datetime.combine(d, datetime.min.time(), UTC).timestamp()) if d else None  # noqa: E731
        risk = {k: req.risk.get(k) for k in req.keys}
        jid = jobs.submit("prop_sim", lambda: jsafe(ps.run(risk, rules, ts(req.start), ts(req.end), trades_dir, data_dir)))
        return {"job": jid}

    @app.get("/api/backtest/registry")
    def backtest_registry():
        pr, td = rb.research("pairs_trading_screen"), rb.research("topdown_structure_gp")
        return jsafe({"pairs": pr.status(), "pairs_defaults": pr.DEFAULTS, "timeframes": list(pr.TF),
                      "topdown_defaults": td.DEFAULTS,
                      "topdown_symbols": [s for s in ("XAUUSD", "EURUSD", "USATECHIDXUSD", "USDJPY") if not pr._peek(s)]})

    @app.post("/api/backtest")
    def backtest(req: BacktestReq):
        if any(isinstance(v, str) and len(v) > 40 for v in req.params.values()):
            raise HTTPException(422, "parameter values must be short")
        if req.strategy == "pairs":
            pr = rb.research("pairs_trading_screen")
            reg = {r["pair"]: r for r in pr.status()}
            if req.target not in reg:
                raise HTTPException(422, f"unknown pair {req.target}; registered: {', '.join(reg)}")
            if reg[req.target]["status"] != "READY":
                raise HTTPException(409, f"{req.target}: WAITING DATA ({reg[req.target]['why']})")
            if unknown := set(req.params) - set(pr.DEFAULTS):
                raise HTTPException(422, f"unknown parameters {sorted(unknown)}")
            a, b = req.target.split("/")
            fn = lambda: pr.run(a, b, req.params, out_dir=trades_dir)                         # noqa: E731
        else:
            td = rb.research("topdown_structure_gp")
            guarded(td.check, req.params)
            if rb.research("pairs_trading_screen")._peek(req.target):
                raise HTTPException(409, f"{req.target}: WAITING DATA (no 2020-2024 M1)")
            fn = lambda: td.run(req.params, req.target, out_dir=trades_dir)                     # noqa: E731
        jid = jobs.submit(f"backtest_{req.strategy}", lambda: jsafe(fn()))
        return {"job": jid}

    @app.get("/api/jobs/{jid}")
    def job(jid: str):
        j = jobs.get(jid)
        if j is None:
            raise HTTPException(404, "no such job")
        return j

    # ---- config -------------------------------------------------------------------------
    @app.get("/api/config/{name}")
    def get_config(name: str):
        return guarded(cfg.read, name)

    @app.put("/api/config/{name}")
    def put_config(name: str, req: ConfigReq):
        return guarded(cfg.write, name, req.doc, req.reason)

    @app.put("/api/config/{name}/apply")
    def put_config_apply(name: str, req: ConfigReq):
        """Command Center save: validated atomic write, then the news files are re-merged into news_blackout.json
        without a network request. The co-pilot reads every config file on each pass (hot reload)."""
        r = guarded(cfg.write, name, req.doc, req.reason or "Command Center")
        if name in ("news_sync", "news_manual"):
            try:
                r["remerged"] = news_sync.remerge(news_paths)
            except Exception as e:                                          # noqa: BLE001
                r["remerge_error"] = f"{type(e).__name__}: {e}"
        return r

    @app.get("/api/config_audit")
    def config_audit():
        return cfg.audit_log()

    # ---- live engine --------------------------------------------------------------------
    def live() -> dict:
        now = datetime.now(UTC)
        j = J()
        st = j.load_state()
        running = cli._engine_running(st, wall())
        broker = st.get("engine_broker")
        status = ("MOCK" if broker == "MockMT5" else "RUNNING") if running else "STOPPED"
        snap = st.get("engine_snapshot") or {}
        out = {"status": status, "now_utc": now.isoformat(timespec="seconds"),
               "et": now.astimezone(NY).strftime("%a %H:%M:%S %Z"), "ist": now.astimezone(IST).strftime("%a %H:%M:%S IST"),
               "heartbeat_age_s": (wall() - st["engine_heartbeat"]) if st.get("engine_heartbeat") else None,
               "engine_pid": st.get("engine_pid"), "broker": broker, "snapshot": snap, "snapshot_stale": not running,
               "locks": {"kill_reason": st.get("kill_reason"), "daily_lock": st.get("daily_lock"), "day": st.get("day"),
                         "daily_locked_today": bool(st.get("daily_lock")) and st.get("daily_lock") == st.get("day"),
                         "consec": st.get("consec"), "paused": st.get("paused")},
               "limits": {}}
        eq, base, init = snap.get("equity"), snap.get("baseline"), snap.get("initial_balance")
        if eq is not None and init:
            out["limits"] = {
                "daily_used_pct": (base - eq) / base * 100 if base else None, "fp_daily_pct": FP_DAILY_PCT,
                "static_used_pct": (init - eq) / init * 100, "fp_static_pct": FP_STATIC_PCT,
                "gk_daily_floor": snap.get("daily_floor"), "gk_overall_floor": snap.get("overall_floor")}
        try:
            cal = load_news(config_dir / "news_blackout.json")
            nxt = cal.next_event(now)
            out["news"] = {"blocked": cal.blocked(now), "valid_until": str(cal.valid_until),
                           "valid_through": cal.through.isoformat(), "warnings": list(cal.warnings),
                           "sync": news_sync.status(news_paths, now),
                           "next": {"utc": nxt[0].isoformat(), "name": nxt[1],
                                    "blackout_in_s": (nxt[0] - cal.before - now).total_seconds()} if nxt else None}
        except Exception as e:                                               # shown, never fatal
            out["news"] = {"error": f"{type(e).__name__}: {e}"}
        rows = j.db.execute("SELECT rowid, ts, kind, data FROM events ORDER BY rowid DESC LIMIT 40").fetchall()
        out["log"] = [{"id": r[0], "ts": r[1], "kind": r[2], "data": r[3]} for r in rows]
        return jsafe(out)

    @app.get("/api/live")
    def get_live():
        return live()

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        o = ws.headers.get("origin")
        if o is not None and o not in origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            while True:
                await ws.send_json(await asyncio.to_thread(live))
                await asyncio.sleep(1.0)
        except (WebSocketDisconnect, RuntimeError):
            return

    def operator(action: str, reason: str, stopped_patch: dict, stopped_kind: str) -> dict:
        now = datetime.now(UTC)
        j = J()
        if cli._engine_running(j.load_state(), wall()):
            j.log(now, "operator", action=action, reason=reason, source="dashboard")
            return {"ok": True, "via": "engine (operator event; it acts within a step)"}
        j.save_state(stopped_patch)
        j.log(now, stopped_kind, reason=reason, source="dashboard")
        return {"ok": True, "via": "journal state (engine stopped; read at its next start)"}

    @app.post("/api/control/pause")
    def pause(req: PauseReq):
        why = f"dashboard: {req.reason}"
        return operator("pause" if req.paused else "resume", req.reason, {"paused": why if req.paused else None},
                        "pause" if req.paused else "resume")

    @app.post("/api/control/kill")
    def kill(req: KillReq):
        return operator("kill", req.reason, {"kill_reason": f"dashboard: {req.reason}"}, "kill")

    @app.post("/api/control/reset")
    def reset(req: ResetReq):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["--journal", jpath, f"reset-{req.what}", "--reason", f"dashboard: {req.reason}", "--yes"],
                          wall=wall)
        if rc == 2:
            raise HTTPException(409, err.getvalue().strip() or "the engine looks alive: stop it first")
        return {"ok": rc == 0, "message": (out.getvalue() + err.getvalue()).strip()}

    # ---- co-pilot (alert only: tickets for manual execution; nothing here can place an order) ---------------
    pilot = {"replay": datetime(2024, 12, 23, 7, 0, tzinfo=UTC)}           # replay clock (<= 2024: 2025+ sealed)
    replay_journal = str(Path(jpath).with_name("copilot_replay.sqlite"))

    files = Path(mt5_files or os.environ.get("MSLE_MT5_FILES") or MT5_FILES)
    feed_mode = os.environ.get("MSLE_COPILOT_FEED") or feed

    def resolve() -> str:
        if feed_mode != "auto":
            return feed_mode
        if sys.platform == "win32" and importlib.util.find_spec("MetaTrader5"):
            return "mt5"
        return "file" if (files / "msle_quotes.csv").exists() else "replay"

    def pilot_feed():
        mode = resolve()
        if mode == "mt5":                                                   # Windows + a logged-in terminal
            import MetaTrader5 as mt5                                       # noqa: PLC0415
            if not mt5.initialize():
                raise HTTPException(503, f"MT5 not reachable: {mt5.last_error()}")
            return cp.MT5Feed(mt5), J()
        if mode == "file":                                                  # macOS: MQL5/MSLE_Export.mq5 indicator
            return cp.FileFeed(files, wall), J()
        return cp.ReplayFeed(data_dir, pilot["replay"]), Journal(replay_journal)

    def feed_status(f) -> dict:
        now = datetime.fromtimestamp(wall(), UTC)
        if isinstance(f, cp.ReplayFeed):
            why = (f"no live source: MT5 export not found in {files}" if feed_mode == "auto"
                   else "replay selected (MSLE_COPILOT_FEED / create_app feed)")
            return {"mode": "REPLAY", "source": "replay", "last_bar_utc": pilot["replay"].isoformat(), "stale": False,
                    "level": "warn", "detail": f"{why}; replay clock {pilot['replay']:%Y-%m-%d %H:%M} UTC"}
        if isinstance(f, cp.FileFeed):
            st = f.status()
            out = {"mode": "LIVE", "source": "mql5-file", "folder": str(files), **st,
                   "last_bar_utc": datetime.fromtimestamp(st["last_tick_utc"], UTC).isoformat() if st["last_tick_utc"] else None}
            if st["writer_age_s"] is None or st["writer_age_s"] > WRITER_STALE_S:
                return out | {"stale": True, "level": "bad", "detail": "MT5 export stopped writing: is MT5 open with "
                              "MSLE_Export on a chart?"}
            if st["tick_age_s"] is None or st["tick_age_s"] > TICK_STALE_S:
                closed = market_closed(now)
                return out | {"stale": not closed, "level": "warn" if closed else "bad",
                              "detail": "market closed (weekend)" if closed else "no new ticks: check the MT5 connection"}
            return out | {"stale": False, "level": "good", "detail": f"MT5 export · {len(st['symbols'])} symbols"}
        return {"mode": "LIVE", "source": "mt5", "last_bar_utc": now.isoformat(), "stale": False, "level": "good",
                "detail": "MetaTrader5 package (read-only)"}

    def state_path(feed) -> Path:
        return Path(jpath).with_name("copilot_replay_state.json" if isinstance(feed, cp.ReplayFeed) else "live_state.json")

    def mirror(feed, j: Journal):
        """data/live_state.json: an atomic, human-readable copy of the co-pilot ledger after every fill / close / skip.
        The journal stays the source of truth (it is what a restart reads)."""
        profile = cp.load_profile(config_dir / "account_profile.json")
        ev = [e for e in j.events() if e["kind"].startswith("copilot_")]
        now = feed.now()
        acct = cp.account(profile, ev, {}, now, feed.account())
        win = profile.asset_reopen_cooldown_min * 60
        cool = [{"symbol": e["symbol"], "side": e["side"], "until_utc": datetime.fromtimestamp(
                 datetime.fromisoformat(e["ts"]).timestamp() + win, UTC).isoformat()}
                for e in ev if e["kind"] == "copilot_fill" and now - datetime.fromisoformat(e["ts"]).timestamp() <= win]
        news_sync.write_json_atomic(state_path(feed), jsafe({
            "updated_utc": datetime.fromtimestamp(now, UTC).isoformat(), "feed": "replay" if isinstance(feed, cp.ReplayFeed) else "live",
            "journal": replay_journal if isinstance(feed, cp.ReplayFeed) else jpath, "open_positions": list(cp.ledger(ev)[0].values()), "today_closed_pnl": acct["today_profit"],
            "day_pnl": acct["day_pnl"], "balance": acct["balance"], "daily_floor": acct["daily_floor"],
            "profit_cap_hit": acct["profit_cap_hit"], "cooldowns": cool,
            "skipped": [e["ticket_id"] for e in ev if e["kind"] == "copilot_skip"]}))

    def trade_r(f: dict, pnl: float) -> float | None:
        risk = abs(f["entry"] - f["stop"]) * f["lots"] * f["contract_size"] * cp.usd_per_quote(f["symbol"], f["stop"]) \
            if f.get("stop") else 0
        return pnl / risk if risk else None

    def watch() -> dict:
        """#7 live cumulative R (README: switch it off at -8R) and the shadow log's resolved 2027 trades (gate P1)."""
        ev = J().events()
        fills = {e["ticket_id"]: e for e in ev if e["kind"] == "copilot_fill"}
        r7 = [e.get("r") if e.get("r") is not None else trade_r(fills[e["ticket_id"]], e["pnl"])
              for e in ev if e["kind"] == "copilot_close" and fills.get(e["ticket_id"], {}).get("strategy") == JPY7]
        r7 = [x for x in r7 if x is not None]
        try:
            on = cp.load_strategies(config_dir / "strategies.json").strategies[JPY7].enabled
        except Exception:                                                   # noqa: BLE001
            on = None
        log_p = Path(os.environ.get("MSLE_SHADOW_LOG") or ROOT / "data" / "shadow_meta_log.jsonl")
        recs = []
        with contextlib.suppress(FileNotFoundError, ValueError):
            recs = [json.loads(x) for x in log_p.read_text().splitlines() if x.strip()]
        pre = {r["ticket_id"]: r for r in recs if r.get("kind") == "pre_trade" and r.get("t_signal", 0) >= LIVE_FROM.timestamp()}
        done = {r["ticket_id"] for r in recs if r.get("kind") == "outcome"} & set(pre)
        scored = [k for k in done if pre[k].get("archetype") != "calendar_flow"]
        return {"jpy7": {"trades": len(r7), "cum_r": float(sum(r7)), "threshold_r": JPY7_STOP_R,
                         "breached": sum(r7) <= JPY7_STOP_R, "enabled": on},
                "shadow": {"resolved": len(scored), "goal": SHADOW_GOAL, "gotobi_resolved": len(done) - len(scored),
                           "logged": len(pre), "log": str(log_p), "mode": "log_only"}}

    def pilot_state():
        feed, j = pilot_feed()
        try:
            profile = cp.load_profile(config_dir / "account_profile.json")
            strats = cp.load_strategies(config_dir / "strategies.json")
        except (ValueError, ValidationError, FileNotFoundError) as e:
            raise HTTPException(422, f"co-pilot config: {e}") from e
        try:
            news = load_news(config_dir / "news_blackout.json")
        except Exception:                                                   # shown as no calendar, never fatal
            news = None
        ev = [e for e in j.events() if e["kind"].startswith("copilot_")]
        snap = cp.snapshot(profile, strats, feed, ev, "replay" if isinstance(feed, cp.ReplayFeed) else news)
        seen = {e["ticket_id"] for e in ev if e["kind"] == "copilot_ticket"}
        for t in snap["tickets"]:
            if t["id"] not in seen:
                j.log(datetime.fromtimestamp(feed.now(), UTC), "copilot_ticket", ticket_id=t["id"], ticket=t)
        snap["feed"] = "replay" if isinstance(feed, cp.ReplayFeed) else "mt5" if isinstance(feed, cp.MT5Feed) else "file"
        snap["replay_utc"] = pilot["replay"].isoformat() if snap["feed"] == "replay" else None
        snap["feed_status"] = feed_status(feed)
        snap["watch"] = watch()
        snap["platform"] = sys.platform
        return snap, feed, j, ev

    @app.get("/api/news/sync")
    def news_sync_status():
        return jsafe(news_sync.status(news_paths))

    @app.post("/api/news/sync")
    def news_sync_now():
        try:
            r = news_sync.sync(news_paths)
        except news_sync.Cooldown as e:
            raise HTTPException(429, str(e)) from e
        except news_sync.SyncError as e:
            raise HTTPException(502, f"ForexFactory sync failed, cached calendar kept: {e}") from e
        return jsafe({k: v for k, v in r.items() if k != "red_folder"} | {"message": (
            f"FF week {r['week']}: {r['ff_events']} red-folder events (+ manual = {r['events']}), "
            f"valid through {r['valid_through']}")})

    @app.get("/api/news")
    def news_detail():
        """Everything the News Engine panel shows: sync status, settings, manual events and the merged calendar."""
        doc = guarded(cfg.read, "news_blackout")
        return jsafe({"status": news_sync.status(news_paths), "settings": news_sync.settings(news_paths),
                      "manual": cfg.read("news_manual") if news_paths["manual"].exists() else {"events": []},
                      "calendar": doc})

    @app.post("/api/notify")
    def notify(req: NotifyReq):
        """macOS Notification Center banner (the browser also chimes). Arguments go to AppleScript as argv, never code."""
        if sys.platform != "darwin":
            return {"ok": False, "detail": f"native notifications need macOS (this is {sys.platform})"}
        r = subprocess.run(["osascript", "-e", "on run argv", "-e",
                            'display notification (item 2 of argv) with title (item 1 of argv) sound name "Glass"',
                            "-e", "end run", req.title, req.body], capture_output=True, text=True, timeout=10)
        return {"ok": r.returncode == 0, "detail": r.stderr.strip()}

    @app.post("/api/shadow/report")
    def shadow_report():
        log_p = os.environ.get("MSLE_SHADOW_LOG") or str(ROOT / "data" / "shadow_meta_log.jsonl")

        def run():
            r = subprocess.run([sys.executable, str(ROOT / "research" / "meta_label_report.py"), "--log", log_p],
                               capture_output=True, text=True, timeout=600, cwd=ROOT,
                               env={**os.environ, "PYTHONPATH": f"{ROOT / 'python'}{os.pathsep}{ROOT / 'research'}"})
            return {"rc": r.returncode, "output": (r.stdout + r.stderr)[-20_000:]}
        return {"job": jobs.submit("shadow_report", run)}

    @app.get("/api/copilot")
    def copilot():
        return jsafe(guarded(lambda: pilot_state()[0]))

    @app.post("/api/copilot/replay")
    def copilot_replay(req: ReplayReq):
        if req.utc is not None:
            t = req.utc if req.utc.tzinfo else req.utc.replace(tzinfo=UTC)
            guarded(rb.check_open, t)
            pilot["replay"] = t.astimezone(UTC)
        if req.reset_ledger:
            j = Journal(replay_journal)
            j.db.execute("DELETE FROM events WHERE kind LIKE 'copilot_%'")
        return {"replay_utc": pilot["replay"].isoformat()}

    def find_ticket(ev, tid):
        return next((e["ticket"] for e in ev if e["kind"] == "copilot_ticket" and e["ticket_id"] == tid), None)

    @app.post("/api/copilot/fill")
    def copilot_fill(req: FillReq):
        _, feed, j, ev = pilot_state()
        t = find_ticket(j.events("copilot_ticket"), req.ticket_id)
        if t is None:
            raise HTTPException(404, "no such ticket")
        if any(e["kind"] == "copilot_fill" and e["ticket_id"] == req.ticket_id for e in ev):
            raise HTTPException(409, "already logged as executed")
        if t["action"] == "exit":
            raise HTTPException(422, "an exit ticket: log the close on the open position instead")
        if any(e["kind"] == "copilot_skip" and e["ticket_id"] == req.ticket_id for e in ev):
            raise HTTPException(409, "this ticket was skipped")
        j.log(datetime.fromtimestamp(feed.now(), UTC), "copilot_fill", ticket_id=req.ticket_id, strategy=t["strategy"],
              symbol=t["symbol"], side=t["side"], lots=req.lots, entry=req.entry,
              stop=req.stop if req.stop is not None else t["stop"], contract_size=t["contract_size"],
              ticket_entry=t["entry"], ticket_lots=t["lots"], spread_pts=req.spread_pts, exit_utc=t.get("exit_utc"),
              note=req.note, source="operator (manual MT5 fill)")
        mirror(feed, j)
        return {"ok": True}

    @app.post("/api/copilot/skip")
    def copilot_skip(req: SkipReq):
        """Skip / missed: the ticket leaves the queue; nothing enters the ledger (no P&L, no cooldown)."""
        _, feed, j, ev = pilot_state()
        if find_ticket(j.events("copilot_ticket"), req.ticket_id) is None:
            raise HTTPException(404, "no such ticket")
        if any(e["kind"] in ("copilot_fill", "copilot_skip") and e["ticket_id"] == req.ticket_id for e in ev):
            raise HTTPException(409, "already logged as executed or skipped")
        j.log(datetime.fromtimestamp(feed.now(), UTC), "copilot_skip", ticket_id=req.ticket_id, reason=req.reason)
        mirror(feed, j)
        return {"ok": True}

    @app.post("/api/copilot/close")
    def copilot_close(req: CloseReq):
        _, feed, j, ev = pilot_state()
        f = cp.ledger(ev)[0].get(req.ticket_id)
        if f is None:
            raise HTTPException(404, "no open logged fill with that ticket id")
        calc = cp.pnl_usd(f["side"], f["entry"], req.exit, f["lots"], f["contract_size"], f["symbol"])
        pnl = req.pnl_usd if req.pnl_usd is not None else calc
        r = trade_r(f, pnl)
        j.log(datetime.fromtimestamp(feed.now(), UTC), "copilot_close", ticket_id=req.ticket_id, exit=req.exit,
              pnl=pnl, pnl_calc=calc, r=r, note=req.note, source="operator (manual MT5 close)")
        mirror(feed, j)
        if not isinstance(feed, cp.ReplayFeed) and r is not None:        # shadow log: live outcomes only, fail-open
            try:
                from msle import shadow_meta                                  # noqa: PLC0415
                shadow_meta.attach_outcome(req.ticket_id, r, pnl)
            except Exception as e:                                          # noqa: BLE001
                logging.getLogger("msle.copilot").warning("shadow outcome not logged for %s: %r", req.ticket_id, e)
        return {"ok": True, "pnl": pnl, "r": r}

    # ---- data ---------------------------------------------------------------------------
    @app.get("/api/ingest")
    def ingest_status():
        return jsafe({"logs": ingest.logs(), "raw_cached": ingest.raw_cached(), "inventory": ingest.inventory()})

    return app
