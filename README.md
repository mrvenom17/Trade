# MSLE v3 — NIFTY / BANKNIFTY futures desk

A single-instrument intraday futures strategy for Zerodha Kite. It is one Python 3.12 process on a uvloop event loop. Order flow (CVD) and VWAP mean reversion feed a Kalman alpha. A cost gate decides whether to cross the spread, rest a passive order or do nothing. The position decays to flat by 15:15 IST.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the models, data flow and failure handling.

```
python/engine.py      event loop, bar synthesizer, models, risk, decisions
python/ems.py         execution router: Kite orders, retries, reconciliation
python/wal.py         DuckDB write-ahead log (orders, fills, kill switches)
scripts/backtest.py   polars/numba walk-forward backtester
config/event_calendar.json   RBI / Budget / holiday halts
```

## Setup

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r python/requirements.txt
cp .env.example .env            # fill KITE_API_KEY etc.
```

Each morning, write that day's Kite access token to `config/kite_access_token`. The engine reloads it when the file changes.

## Run

```bash
set -a; source .env; set +a
python python/engine.py                    # live
python python/engine.py --reset-kill       # clear kill switches; only 09:00–09:15 IST, engine stopped
```

## Verify

```bash
cd python && python engine.py --selftest && python ems.py      # math + execution checks (no network)
python scripts/backtest.py --data data/ohlcv_1min.csv --train 10d --test 5d   # smoke run on bundled synthetic data
python scripts/backtest.py --data <nifty_fut_1min.parquet>      # real run: 6mo train / 1mo test
```

The backtester expects a continuous front-month futures series with the columns `timestamp, open, high, low, close, volume`. The repo doesn't include one. Pass `--lot` to match the lot size in force for your data period: NIFTY was 75 from late 2024 and 65 from January 2026.

## Before going live

- Keep `config/event_calendar.json` current: the 2027 NSE holidays, the Budget date, and RBI MPC dates beyond FY27.
- Set `FREEZE_QTY` from the latest NSE circular. Kite's instrument dump has no freeze quantity.
- Check the STT rate (`STT_SELL_PCT` in `engine.py`) after every Union Budget.
- Check your account's SEBI retail-algo registration (`KITE_ALGO_ID`) and static-IP requirement.
