"""Schema-validated, atomic edits of the three files the dashboard may change, with history and an audit log.

  risk_limits    only risk_per_trade_pct, max_spread_points, spread_median_mult (the rest stays as on disk);
                 the merged file must also pass msle.config.load_risk's own checks.
  news_blackout  the whole file (pydantic schema below), and it must load with msle.news.load_news.
  strategies     config/strategies.json: per-strategy live parameters for the co-pilot (msle.copilot.StrategiesFile:
                 symbol, contract size, lot step, risk %, spread cap, ATR / trigger / stop multiples, ET windows,
                 catastrophe stop); only rules with a live signal can be enabled.
  account_profile  config/account_profile.json: the account's rules (msle.copilot.AccountProfile; default
                 Alpha Capital Direct $2,500). execution_mode can only be "copilot_alert_only".
  news_sync      config/news_sync.json: ForexFactory filter (impact, currencies, blackout minutes, symbol map).
  news_manual    config/news_blackout_manual.json: hand-entered blackout events (merged by msle.news_sync).

A write goes to a temp file in the same folder, is fsynced and os.replace()d over the old one (no torn file).
The previous version is copied to data/config_history/<name>.<UTC stamp>.json and a unified diff is appended to
data/config_audit.jsonl. The engine reads config at start: edits take effect on its next restart.
"""
import difflib
import getpass
import json
import os
import shutil
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..config import CONFIG_DIR, load_risk
from ..copilot import KNOWN, AccountProfile
from ..copilot import StrategiesFile as CopilotStrategies
from ..news import load_news

ROOT = CONFIG_DIR.parent
HISTORY = ROOT / "data" / "config_history"
AUDIT = ROOT / "data" / "config_audit.jsonl"
STRATEGY_NAMES = KNOWN


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RiskEdit(Strict):
    risk_per_trade_pct: Annotated[float, Field(ge=0.05, le=1.0)] | None = None
    max_spread_points: Annotated[float, Field(gt=0, le=500)] | None = None
    spread_median_mult: Annotated[float, Field(ge=1.0, le=5.0)] | None = None


class NewsEvent(Strict):
    utc: str
    name: Annotated[str, Field(min_length=1, max_length=160)] = "high-impact news"
    symbols: Annotated[list[Annotated[str, Field(pattern=r"^(\*|[A-Za-z0-9._#-]{2,20})$")]], Field(min_length=1)] | None = None
    currency: str | None = None
    source: str | None = None

    @field_validator("utc")
    @classmethod
    def _utc(cls, v: str) -> str:
        if not v.endswith("Z"):
            raise ValueError("must be a UTC time ending in Z, e.g. 2027-01-08T13:30:00Z")
        datetime.fromisoformat(v.replace("Z", "+00:00"))
        return v


class NewsFile(Strict):
    valid_until: date
    valid_through: str | None = None                  # written by msle.news_sync (Friday 23:59 UTC of the FF week)
    source: str | None = None
    synced_utc: str | None = None
    week: str | None = None
    warnings: list[dict] = []
    minutes_before: Annotated[int, Field(ge=0, le=240)] = 5
    minutes_after: Annotated[int, Field(ge=0, le=240)] = 5
    flatten: bool = False
    flatten_lead_min: Annotated[int, Field(ge=0, le=60)] = 2
    events: Annotated[list[NewsEvent], Field(max_length=2000)]


class NewsSyncFile(Strict):
    url: Annotated[str, Field(pattern=r"^https://nfs\.faireconomy\.media/[A-Za-z0-9_./-]+\.json$")]
    impact: Annotated[list[Literal["High", "Medium", "Low"]], Field(min_length=1)]
    currencies: Annotated[list[Annotated[str, Field(pattern=r"^[A-Z]{3}$")]], Field(min_length=1, max_length=12)]
    pre_minutes: Annotated[int, Field(ge=0, le=120)]
    post_minutes: Annotated[int, Field(ge=0, le=120)]
    currency_symbols: dict[Annotated[str, Field(pattern=r"^[A-Z]{3}$")],
                           Annotated[list[Annotated[str, Field(pattern=r"^(\*|[A-Za-z0-9._#-]{2,20})$")]], Field(min_length=1)]]


class ManualNewsFile(Strict):
    note: Annotated[str, Field(max_length=500)] | None = None
    events: Annotated[list[NewsEvent], Field(max_length=200)]


FILES = {"risk_limits": "risk_limits.json", "news_blackout": "news_blackout.json", "strategies": "strategies.json",
         "account_profile": "account_profile.json", "news_sync": "news_sync.json",
         "news_manual": "news_blackout_manual.json"}


class ConfigManager:
    def __init__(self, config_dir: Path = CONFIG_DIR, history: Path = HISTORY, audit: Path = AUDIT):
        self.dir, self.history, self.audit = Path(config_dir), Path(history), Path(audit)

    def path(self, name: str) -> Path:
        if name not in FILES:
            raise KeyError(name)
        return self.dir / FILES[name]

    def read(self, name: str) -> dict:
        p = self.path(name)
        if name == "account_profile" and not p.exists():
            return AccountProfile().model_dump()
        return json.loads(p.read_text())

    def validate(self, name: str, patch: dict) -> dict:
        """The full new document for `patch`, or ValueError / pydantic.ValidationError."""
        if name == "risk_limits":
            edit = RiskEdit.model_validate(patch).model_dump(exclude_none=True)
            new = {**self.read(name), **edit}
            self._check_with(new, lambda p: load_risk(p))
        elif name == "news_blackout":
            new = json.loads(NewsFile.model_validate(patch).model_dump_json())
            self._check_with(new, lambda p: load_news(p))
        elif name == "account_profile":
            new = AccountProfile.model_validate(patch).model_dump()
        elif name == "news_sync":
            new = NewsSyncFile.model_validate(patch).model_dump()
        elif name == "news_manual":
            new = ManualNewsFile.model_validate(patch).model_dump(exclude_none=True)
        else:
            new = json.loads(CopilotStrategies.model_validate(patch).model_dump_json())
        return new

    def _check_with(self, doc: dict, loader):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "check.json"
            p.write_text(json.dumps(doc))
            try:
                loader(p)
            except (AssertionError, TypeError, ValueError, KeyError) as e:
                raise ValueError(f"rejected by the engine's own loader: {e or type(e).__name__}") from e

    def write(self, name: str, patch: dict, reason: str = "", user: str | None = None) -> dict:
        new = self.validate(name, patch)
        p = self.path(name)
        old_text = p.read_text() if p.exists() else ""
        new_text = json.dumps(new, indent=2) + "\n"
        diff = "".join(difflib.unified_diff(old_text.splitlines(True), new_text.splitlines(True), f"{p.name} (before)",
                                            f"{p.name} (after)"))
        if not diff:
            return {"changed": False, "diff": ""}
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        self.history.mkdir(parents=True, exist_ok=True)
        if p.exists():
            shutil.copy2(p, self.history / f"{name}.{stamp}.json")
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(new_text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self.audit.parent.mkdir(parents=True, exist_ok=True)
        with self.audit.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(UTC).isoformat(timespec="seconds"), "file": p.name,
                                "user": user or getpass.getuser(), "reason": reason, "diff": diff}) + "\n")
        return {"changed": True, "diff": diff, "backup": f"{name}.{stamp}.json" if old_text else None}

    def audit_log(self, limit: int = 50) -> list[dict]:
        if not self.audit.exists():
            return []
        return [json.loads(x) for x in self.audit.read_text().splitlines()[-limit:]][::-1]
