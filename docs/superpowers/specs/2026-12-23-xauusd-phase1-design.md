# XAUUSD v1 — Phase 1 design (risk gatekeeper + mock MT5)

## Why
The owner's day job blacks out 9 AM–8 PM IST, which rules out NSE intraday. XAUUSD on MT5
trades London/NY liquidity unattended and fits prop-firm evaluations (FundingPips 2-Step Flex,
FTMO-style). Because nobody watches during London open and the overlap, the automatic flatten
and `/kill` are the main safety nets.

## Decided by the owner
- Fresh build on branch `xauusd-v1`. Salvage only Garman-Klass and the polars/numba backtester.
- v1 live side: a single-process asyncio app with a strict Strategy / Risk Gatekeeper / MT5 Executor
  split, SQLite logging and Telegram alerts. No ZMQ/FlatBuffers/Redis, no React UI.
- Build order: 1 gatekeeper + mock → 2 research lab → 3 live engine + VPS → 4 UI.
- Daily drawdown, FTMO-style: baseline = max(opening balance, opening equity) at 00:00 platform
  time (UTC+2/+3, aligned to 17:00 New York). Floating PnL always counts. 2.0% internal cap
  (firm: 4–5%). 8.0% static overall floor from the initial balance (firm: 10–12%). All values
  live in `config/risk_limits.json`.
- An injectable clock, a Broker interface with a mock MT5, and a test that bans broker imports in strategies.

## Approaches considered
- **Gatekeeper owns a clock and runs its own asyncio tasks.** Harder to test at exact instants. Rejected.
- **Pure gatekeeper that takes `now`, called by the app loop (chosen).** Deterministic tests,
  one flatten pass per call, and retries come for free from the supervise cadence.
- **A thin adapter class over MT5.** Unneeded: the Broker protocol uses MT5's own function names,
  so the real adapter is the `MetaTrader5` module.

## Calls made by the builder
- Reset as `America/New_York 17:00` rather than a fixed UTC+2/+3 offset: same instant, and it follows US DST.
- Sessions in London time: 08:00–11:00 and 13:00–16:30. Rollover blackout 30 min before to 60 min after.
- Flatten whenever outside [first session open, hard flatten 20:30 UTC]. This also covers
  weekends and a late restart.
- Sizing is also capped by drawdown headroom at 1.5× stop slippage, so one trade can't breach the floor.
- Overall-floor breach → `KILLED` (manual reset); daily/tilt → `LOCKED_DD` (lapses at the next reset).
- Any position on the symbol counts as ours (dedicated prop account) and gets adopted or flattened.
- The NIFTY engine and backtester are parked in `research/legacy/` as reference for Phase 2.

## Left for later phases
Telegram, the asyncio engine loop and the CLI (`--reset-kill`) come in Phase 3. The real
broker's filling mode and contract specs get checked on demo.
