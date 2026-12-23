# MSLE v3 — XAUUSD Market State & Liquidity Engine

An intraday Spot Gold (XAUUSD) system for MetaTrader 5, built for prop-firm evaluations
(FundingPips 2-Step Flex / FTMO-style rules). Research and training run on macOS. Live execution
runs on a Windows VPS as one asyncio process with a hard split between Strategy, Risk Gatekeeper
and MT5 Executor.

The full target design is in [docs/blueprint.md](docs/blueprint.md). v1 deliberately leaves out
the ZeroMQ/FlatBuffers/Redis multi-process stack and the React cockpit.

## Status

| Phase | Scope | State |
| :-- | :-- | :-- |
| 1 | 6-gate Risk Gatekeeper, MT5 executor, mock MT5, SQLite journal | **done** |
| 2 | Research lab: Dukascopy ingest, features, triple-barrier, purged WFO LightGBM, Monte Carlo, ONNX export | **built**, tested on synthetic data; first real run pending the data download |
| 3 | Live asyncio engine, real `MetaTrader5` adapter, Telegram alerts + `/kill`, Windows NSSM deploy, 2-week demo | |
| 4 | Cockpit UI | after Phase 3 is stable on demo |

## Layout

```text
config/risk_limits.json      prop-firm caps, sizing, spread filter (all gatekeeper parameters)
config/session_xauusd.json   London windows, 5 PM New York rollover blackout, hard flatten time
config/research.json         trigger, barrier geometry, costs, WFO windows, LightGBM, promotion gate
python/msle/
  models.py                  OrderIntent, Decision, Fill, Tick, State
  config.py                  JSON → frozen dataclasses, with sanity checks
  risk_gatekeeper.py         the six gates, state machine, daily baseline, locks, EOD flatten
  executor.py                server-side SL/TP bracket orders, retries, idempotency, flatten
  broker.py                  the MetaTrader5 calls we use (Protocol + constants)
  mock_mt5.py                in-memory MT5: fills, SL/TP, gaps, slippage, failure injection
  journal.py                 SQLite event log + persisted gatekeeper state
  sessions.py                session windows, rollover, trading-day reset, flatten rule (live + research)
  features.py                stationary features shared by research and live (no lookahead)
  strategies/displacement.py Stage A: 5M body > 1.5·ATR14 in session
  strategies/                pure triggers; may not import the broker (enforced by a test)
research/
  dukascopy_ingest.py        Dukascopy M1 bid/ask (or ticks) → research/data/*.parquet, cached, rate-limited
  backtest.py                loading, 5M bars, WFO windows, metrics, gatekeeper-rules account sim
  triple_barrier.py          numba barrier resolution on M1 bid/ask, live SL/TP geometry, net of costs
  walk_forward.py            purged + embargoed WFO LightGBM meta-labeler, threshold selection
  monte_carlo.py             10,000-path block bootstrap: MDD95/99, risk of ruin, Sharpe CI, gate
  export_onnx.py             challenger.onnx + metadata, parity check, --promote to champion
models/                      champion.onnx + metadata.json (committed when promoted)
tests/                       pytest: gates, calendar/DST, restarts, executor chaos, features, barriers, pipeline
```

## Setup and tests

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -e '.[research,dev]'      # macOS: brew install libomp (LightGBM)
pytest -q
```

## Research loop (macOS)

```bash
python research/dukascopy_ingest.py --from 2025-01-01 --to 2026-11-30   # slow: Dukascopy throttles (~40 s/file)
python research/walk_forward.py          # OOS folds, primary-only vs meta-filtered account sims
python research/monte_carlo.py           # MC gate on the meta-filtered OOS trades
python research/export_onnx.py --promote # challenger → champion only if every gate passes
```

Dukascopy spreads (median ~0.5 on XAUUSD) are wider than a raw-spread prop account's, so
research costs are conservative, and the account sim leaves out the absolute spread gate
(35 points would reject every Dukascopy bar).

## Risk rules (defaults, all in `config/`)

- **Daily loss:** 2.0% below `max(balance, equity)` at the trading-day reset. The reset is
  17:00 New York, which equals 00:00 in UTC+2 (winter) / UTC+3 (summer) platform time.
  Floating PnL counts. A breach flattens everything and locks entries until the next reset.
- **Overall loss:** equity at or below 92% of `initial_balance` (static) kills trading until a manual reset.
- **Tilt:** 3 consecutive losing trades lock the rest of the day.
- **Spread:** reject when the spread exceeds 35 points or 1.5× the 15-minute rolling median.
  Entries wait until 100 spread samples have been seen.
- **Sizing:** 0.5% risk per trade, optionally scaled down by quarter-Kelly from the model's
  probability. The stop must be within 0.5–4 ATR. The size is also capped so that a stop filled at
  1.5× its distance still can't breach the floor. One position at a time.
- **Session:** entries only 08:00–11:00 and 13:00–16:30 London time, Mon–Fri, never within
  30 min before / 60 min after 17:00 New York.
- **Hard flatten:** 20:30 UTC. Outside session open → flatten time, any position is closed
  (this also covers weekends and a restart after the cutoff).

## Before going live

- Set `initial_balance` to the evaluation account's starting balance.
- Confirm the firm's reset time and timezone, and change `day_reset_*` if it differs.
- Check the broker's XAUUSD contract size, commission and filling mode (`ORDER_FILLING_IOC`
  default in `Executor`) on the demo account.
