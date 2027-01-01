"""python -m msle.dashboard  ->  http://127.0.0.1:8000  (local only; the bind address is not configurable)."""
import argparse
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--journal", default=None, help="SQLite path (default: $MSLE_JOURNAL or data/msle.sqlite)")
    args = ap.parse_args()
    import uvicorn                                                            # noqa: PLC0415

    from .api import create_app                                               # noqa: PLC0415
    os.chdir(Path(__file__).resolve().parents[3])                             # repo root, as the engine and cli expect
    uvicorn.run(create_app(args.journal, port=args.port, news_autosync=True, feed="auto"), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
