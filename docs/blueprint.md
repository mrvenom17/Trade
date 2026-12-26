# MSLE v3 — target blueprint

> The full target design, as specified by the owner. v1 deliberately simplifies it: one asyncio
> process instead of ZeroMQ + FlatBuffers + Redis, SQLite instead of QuestDB, and no UI until
> Phase 3 is stable on demo. See the README for what exists today.
>
> **Hosting caveat (2026-12-25):** "Windows VPS" below means a broker demo, or a prop firm that
> explicitly allows VPS use. FundingPips' Help Center prohibits VPN/VPS while accessing the trading
> account and allows a personal EA with proof of ownership. FundingPips accounts therefore run from a
> residential machine with a stable IP region (README, "Broker / prop-firm hosting").
>
> **Retired:** the trend_eff regime filter (prior 5-day trend efficiency in [0.38, 0.82]) failed the
> locked 2020–2024 test (-0.073R, t = -2.00). The session_orb trigger is retired as well: it
> loses after costs, and no meta-labeler of it passed the Monte Carlo gate. Stage B (the ONNX
> meta-labeler) is paused until a rules-only Stage A trigger is at least breakeven net of costs.
>
> **Parked (2026-12-25): intraday London/NY XAUUSD.** In 2020–2024, all of gold's drift came in
> overnight, Asia and weekend hours. London + NY returned −172 bps, and every intraday anomaly was
> below the ~1.7 bps cost floor (README, "Intraday London/NY XAUUSD parked").
>
> **Closed (2026-12-26): intraday XAUUSD and EURUSD.** The 17 report-strategy rows and 12 ML
> meta-labeling runs on 2020–2024 (`report_strategies_screen.py`) were indistinguishable from zero:
> the best row had t = 0.85, and no run cleared the Monte Carlo gate (README, "Intraday XAUUSD and
> EURUSD closed"). The next direction is undecided.

## Executive Summary

**MSLE v3** is an event-driven algorithmic trading and market-state engine for **1-minute and
5-minute intraday execution on Spot Gold (XAUUSD)**.

It decouples **Offline Research & Model Training (macOS)** from **24/5 Live Execution & Data
Collection (Windows VPS + MetaTrader 5)**, with a strict process architecture, a **Deterministic
Risk Gatekeeper** and an offline **Meta-Labeling ML Pipeline**.

## Core Architectural Philosophy

1. **Strict Plane Separation:** research, backtesting, Monte Carlo and retraining never run on the live server
   (they run on the Mac, or on Google Colab for heavier weekly training).
2. **Zero Direct Broker Access for Strategies:** strategies and models never import `MetaTrader5`;
   every signal is an `OrderIntent` audited by the Risk Gatekeeper.
3. **Broker-Native Zero-Cost Data:** Dukascopy tick/M1 history for research; live Bid/Ask from the MT5 terminal.
4. **Offline Adaptation, Never Online Drift:** weekend Champion-Challenger walk-forward retraining only.
5. **24/5 Data Collection, Selective Execution:** collect all week, trade only London Open and the
   London–NY overlap, with rollover blackouts and hard end-of-day flattening.

## Target components

- **Broker bridge (VPS):** `mt5_publisher.py` polls ticks at 50–100 ms; `mt5_executor.py`
  dispatches server-side bracket orders (SL + TP) with `order_check` and an idempotent `magic_number`.
- **Engine (VPS):** 1M/5M bar aggregation, stationary features, two-stage decision:
  - Stage A, primary structural trigger (London/NY breakout, Order Block displacement, VWAP pullback) → side.
  - Stage B, ONNX meta-labeler `champion.onnx` → P(TP before SL); drop if below `p_threshold` (e.g. 0.55).
- **Risk Gatekeeper (VPS):** 6 hard gates (state, session/rollover, daily drawdown, consecutive
  losses, spread, sizing) and an INIT → ARMED → IN_POSITION → FLATTENING → LOCKED_DD → SLEEP state machine
  with crash reconciliation via `positions_get`.
- **TCA & alerts (VPS):** slippage (`fill_price − signal_price`) logging; Telegram fills, PnL,
  heartbeats, `/status` and `/kill`.
- **Research lab (macOS, with weekly training on Google Colab + Drive):** `dukascopy_ingest.py`, `triple_barrier.py`, `walk_forward.py`
  (purged + embargoed, LightGBM `max_depth` 3–5, strong L1/L2, `min_child_samples ≥ 50`),
  `monte_carlo.py` (10,000-path block bootstrap: MDD95/99, risk of ruin, Sharpe CI),
  `export_onnx.py` (`champion.onnx` + `metadata.json` with ordered `feature_names`,
  `p_threshold`, training window, SHA-256, OOS EV baseline).
- **Cockpit (macOS):** React + Vite + Zustand + lightweight-charts over Tailscale.
- **Ops:** NSSM services on Windows Server 2022.

## Features (all stationary)

- **Order Blocks:** displacement `|C − O| > k·ATR14` (k ≥ 1.5); FVG `Low[t+1] − High[t−1] > 0`;
  feature `d_OB = (C − Mid_OB) / ATR14` to the nearest unmitigated OB.
- **Garman-Klass variance:** `σ² = mean[ ½ ln(H/L)² − (2 ln 2 − 1) ln(C/O)² ]`.
- **Bar efficiency:** `|C − O| / max(H − L, ε)`.
- **Spread drag:** `(Ask − Bid) / ATR14`.
- **VWAP z:** `(C − VWAP) / ATR14` (session VWAP).
- **Tick velocity:** 30 s ticks/s ÷ 15 min rolling median.
- **Time:** `sin/cos(2π · minute_of_day_UTC / 1440)`.
- **Regime context (optional):** COMEX GC / GLD options GEX (positive = mean-revert, negative =
  trend, expiry pinning), or an HMM volatility-regime proxy when options data is unavailable.

## Labels, EV and sizing

- **Triple barrier:** upper `Entry + k1·ATR` → 1; lower `Entry − k2·ATR` → 0; vertical 45–60 min → 0 or net-of-spread.
- **Net EV:** `EV = P·TP − (1 − P)·SL − c`, with c = spread + observed slippage from live TCA.
- **Base sizing:** `L = Equity · r / (SL_points · TickValue)`.
- **Kelly:** `f* = P − (1 − P)/b`, b = TP/SL; apply 0.25 · f*, hard-capped at `RISK_PER_TRADE_PCT` (0.5–0.75%).

## Promotion gate (weekend: Google Colab for training, macOS for review)

Until the research hardware is upgraded, weekly training runs in Google Colab
(`research/colab_train.ipynb`). The Parquet data lake lives in Google Drive (`MyDrive/MSLE/data`),
so history is never re-downloaded. The notebook pulls `xauusd-v1`, trains, stress-tests and
writes `challenger.onnx` + `metadata.json` to `MyDrive/MSLE/runs/<time>/`. Review and the Git
commit of a promoted champion stay on the Mac. The live VPS only ever pulls a committed champion.

1. Sync the week's ticks and fills from the VPS (to Drive, for the Colab run).
2. Drift & TCA audit: live win rate and slippage vs the `metadata.json` baseline; update cost c.
3. Purged walk-forward on a rolling 6-month window with a 24 h embargo → `challenger.onnx`.
4. Monte Carlo (10,000 paths) must pass the MDD95 and risk-of-ruin limits; `--sim` replay of
   champion vs challenger on the last 2–4 weeks of captured broker ticks.
5. Promote only if the challenger beats the champion on net EV, profit factor and MDD95.

Live concept-drift kill switch: if the rolling 30-trade win rate falls more than 2σ below the OOS
baseline, halve size or pause until the weekend review.

## Disclaimer

This is an engineering and research framework. Leveraged XAUUSD trading can lose capital.
Validate on demo, audit TCA drift, and check broker / prop-firm algorithmic-trading rules first.
