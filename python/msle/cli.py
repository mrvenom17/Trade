"""Operator CLI for the journal, used with the engine stopped.

    python -m msle.cli status
    python -m msle.cli reset-kill --reason "reviewed: broker outage, not a strategy fault" [--yes]
    python -m msle.cli reset-daily-lock --reason "..." [--yes]
    python -m msle.cli news [--file config/news_blackout.json]

Resets edit the persisted gatekeeper state and log who/why in the journal. They refuse while the
engine's heartbeat is fresh (a running engine would overwrite them), unless --force.
A reset daily lock comes straight back if equity is still at or below the daily floor: the
gatekeeper re-checks it on the next supervise().
"""
import argparse
import getpass
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from .config import CONFIG_DIR
from .engine import HEARTBEAT_S, load_env
from .journal import Journal
from .news import load_news


def _engine_running(state: dict, now_wall: float) -> bool:
    hb = state.get("engine_heartbeat") or 0.0
    return 0 <= now_wall - hb < 3 * HEARTBEAT_S


def main(argv=None, wall=time.time) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--journal", default=None, help="SQLite path (default: $MSLE_JOURNAL or data/msle.sqlite)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    for name in ("reset-kill", "reset-daily-lock"):
        p = sub.add_parser(name)
        p.add_argument("--reason", required=True)
        p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
        p.add_argument("--force", action="store_true", help="even if the engine heartbeat looks fresh")
    p = sub.add_parser("news")
    p.add_argument("--file", type=Path, default=CONFIG_DIR / "news_blackout.json")
    args = ap.parse_args(argv)
    now = datetime.now(UTC)

    if args.cmd == "news":
        cal = load_news(args.file)
        print(f"valid_until {cal.valid_until}  window -{cal.before} / +{cal.after}  flatten {cal.flatten}")
        print("BLOCKED NOW:", cal.blocked(now) or "no")
        for t, name in [(t, n) for t, n in cal.events if t + cal.after > now][:10]:
            print(f"  {t:%a %Y-%m-%d %H:%M} UTC  {name}")
        return 0

    load_env()
    j = Journal(args.journal or os.environ.get("MSLE_JOURNAL") or "data/msle.sqlite")
    st = j.load_state()
    if args.cmd == "status":
        for k in ("day", "baseline", "consec", "daily_lock", "kill_reason", "tickets", "engine_heartbeat"):
            print(f"{k:17s} {st.get(k)}")
        print("engine running:", _engine_running(st, wall()))
        return 0

    if _engine_running(st, wall()) and not args.force:
        print("the engine looks alive (fresh heartbeat): stop it first, or pass --force", file=sys.stderr)
        return 2
    if args.cmd == "reset-kill":
        if not st.get("kill_reason"):
            print("not killed: nothing to reset")
            return 0
        what, patch = f"kill: {st['kill_reason']}", {"kill_reason": None}
    else:
        if not st.get("daily_lock"):
            print("no daily lock: nothing to reset")
            return 0
        what, patch = f"daily lock of {st['daily_lock']} (loss streak {st.get('consec')})", {"daily_lock": None, "consec": 0}
    if not args.yes and input(f"reset {what}? type 'reset' to confirm: ").strip() != "reset":
        print("aborted")
        return 1
    j.save_state(patch)
    j.log(now, args.cmd.replace("-", "_"), reset=what, reason=args.reason, user=getpass.getuser())
    print(f"reset {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
