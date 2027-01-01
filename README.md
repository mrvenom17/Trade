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
| 3 | Live asyncio engine, real `MetaTrader5` adapter, Telegram alerts + `/kill`, Windows NSSM deploy, 2-week demo | engine, Telegram, news blackout, operator CLI **built and tested on MockMT5**; MT5 adapter, deploy and demo pending a strategy that clears the gate |
| 4 | Cockpit UI | after Phase 3 is stable on demo |

## Layout

```text
config/risk_limits.json      prop-firm caps, sizing, spread filter (all gatekeeper parameters)
config/session_xauusd.json   London windows, 5 PM New York rollover blackout, hard flatten time
config/research.json         trigger, barrier geometry, costs, WFO windows, LightGBM/logreg, promotion gate
config/news_blackout.json    high-impact USD release times (UTC), ±5 min window, valid_until
python/msle/
  models.py                  OrderIntent, Decision, Fill, Tick, State
  config.py                  JSON → frozen dataclasses, with sanity checks
  risk_gatekeeper.py         the six gates, state machine, daily baseline, locks, EOD flatten
  executor.py                server-side SL/TP bracket orders, retries, idempotency, flatten
  broker.py                  the MetaTrader5 calls we use (Protocol + constants)
  mock_mt5.py                in-memory MT5: fills, SL/TP, gaps, slippage, failure injection
  journal.py                 SQLite event log + persisted gatekeeper state
  engine.py                  asyncio loop: ticks → bars → strategy → gatekeeper; Telegram task; --broker mock|mt5
  telegram.py                Bot API client (stdlib): alerts, /status, /kill; only the configured chat
  news.py                    news blackout calendar: entry gate, optional pre-event flatten, fails closed
  cli.py                     operator CLI: status, reset-kill, reset-daily-lock, news (engine stopped)
  sessions.py                session windows, rollover, trading-day reset, flatten rule (live + research)
  features.py                stationary features shared by research and live (no lookahead)
  strategies/displacement.py Stage A triggers: displacement, displacement_pullback, vwap_fade
  strategies/                pure triggers; may not import the broker (enforced by a test)
research/
  dukascopy_ingest.py        Dukascopy M1 bid/ask (or ticks) → research/data/*.parquet, cached, rate-limited
  backtest.py                loading, 5M bars, WFO windows, metrics, gatekeeper-rules account sim
  triple_barrier.py          numba barrier resolution on M1 bid/ask, live SL/TP geometry, net of costs
  walk_forward.py            purged + embargoed WFO LightGBM meta-labeler, threshold selection
  monte_carlo.py             10,000-path block bootstrap: MDD95/99, risk of ruin, Sharpe CI, gate
  export_onnx.py             challenger.onnx + metadata, parity check, --promote to champion
  colab_train.ipynb          weekly training on Google Colab with data on Google Drive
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

Stage A is set in `config/research.json`: `trigger` (`displacement` = body > 1.5·ATR14 at market;
`displacement_pullback` = same signal, limit at the body's 50% within 6 M1 bars, unfilled signals
dropped; `vwap_fade` = fade a displacement bar whose close is > 1.5 ATR from session VWAP) and
`timeframe` (`"5m"` or `"15m"`). All three scripts also take `--trigger`, `--timeframe` and
`--spread-override 0.25`. The last replaces Dukascopy's spread with a constant to separate signal
edge from spread drag; never promote a model trained with it. Note `max_hold_min` (60) is only 4
bars on 15M.

Meta-labeler options (config keys or flags on all three scripts): `model` `lightgbm` | `logreg`
(StandardScaler + LogisticRegression, exported to ONNX via skl2onnx with the scaler inside the
graph); `threshold` `grid` | `breakeven` (take when p > (1 + c_R)/(1 + b), no tuning);
`context_features` / `--context` (prior trading day's high/low/close distance, bar ATR / 1h ATR,
daily ATR(5)/ATR(20); live needs 22 trading days of bars for these). Any other key:
`--set key=value`, e.g. `--set sl_atr=2.0 --set trend_filter=vwap_aligned`.

`research/locked_eval.py` (and the notebook's `LOCKED_EVAL` cell) runs the two pre-committed
session_orb rules on 2020–2024 by year against every signal. The rules and pass criteria are
fixed inside the file. Run it once, when the download is complete.

### History and the bid-only download

`dukascopy_ingest.py --bid-only` fetches BID candles only (half the files). Those Parquet bars
have null `ask_*` / `spread`, and every research run on them must pass `--spread-override`
(e.g. 0.25). Without it, `build_events` stops with an error instead of reading the missing spread as zero.
This includes default runs over `research/data/`, once bid-only years are in that folder, and the
Colab notebook (set `SPREAD_OVERRIDE`). Each request logs `ok 42.1s …` or `retry n …`, so a
stalled Dukascopy feed is visible at once.

**Symbols:** `--symbol XAUUSD|EURUSD|USDJPY|USATECHIDXUSD`.
- Each symbol has its own `.bi5` divisor (1e3 / 1e5 / 1e3 / 1e3) and plausible price range,
  checked on every day; each was verified on 2020-01-07.
- Files stay separate: `<symbol>_m1_<year>.parquet` and `raw/<SYMBOL>/`. Research defaults
  (`load_m1`) still read only `xauusd_m1_*`.
- `research/eda_microstructure.py --symbol …` runs the read-only EDA on any of them.

### Research status (2026-12-24)

- Stage A on 2025 (0.25 spread, $7/lot, rules only): displacement, pullback, VWAP fade and
  Asian sweep have no edge that holds in both halves of 2025. `session_orb` (5m/60, 30m range,
  vwap_aligned, 2.0/3.0) is the lead: +0.04 to +0.05R per trade for the year, negative in Jan–Jun
  (`stage_a_study.py`, `regime_study.py`).
- Meta-labeling (`ml_stage1.py`, CPCV N=6 k=2 on 2025): logreg on base + context features with the
  fixed breakeven cutoff p > (1 + c_R)/(1 + b) is the best config (+0.126R median path vs +0.062R
  for every signal, AUC 0.54). Brier is worse than the base rate and DSR is not significant, so
  Stage 2 models (xgboost, catboost, HMM, ensembles) are on hold.
- **2026 is no longer clean for session_orb + ML.** `ml_stage1.py`'s walk-forward diagnostic read it.
  2020–2024 is the clean out-of-sample test for (a) logreg base+ctx with the breakeven cutoff and
  (b) the trend_eff hypothesis: trade session_orb only when the prior 5-day trend efficiency is in
  [0.38, 0.82]. Both are fixed now and are not re-tuned on 2020–2024.

### Locked 2020–2024 result (2026-12-25, `locked_eval.py`)

- **trend_eff: retired.** -0.073R, t = -2.00, positive in 1 of 5 years. It is no longer a candidate.
  `ev["trend_eff"]` stays in `build_events` only because `locked_eval.py` reads it.
- **logreg (base + context, breakeven cutoff):** 276 trades, +0.093R (t = 1.39), PF 1.20. Every
  signal on the same months was -0.075R. Positive in 4 of 5 years; worst yearly MDD 6.3%. It passes
  4 of 5 criteria and fails t ≥ 2. Nothing has been tuned since. `research/audit_logreg.py` is the
  read-only forensic audit of these trades.

### session_orb retired; ML paused (2026-12-25)

- **`ml_stage2.py`** (24/36-month windows over 2020–2025, no `spread_atr`): regularized,
  calibrated logreg reached positive Brier skill (+0.014) with stable coefficients (93% of signs
  stable at 36 months). With honest probabilities, though, only 8–16 signals in three years
  cleared breakeven. LightGBM and catboost were worse. No model passed the Monte Carlo gate.
- **session_orb is retired.** Every signal loses after costs (−0.03 to −0.07R), and no filter of
  it produced ≥100 trades with positive EV. The 6-month logreg's +0.093R most likely came from
  overconfident probabilities clearing the cutoff, not from a real edge.
- **All meta-labeling is paused** until a raw Stage A trigger is at least breakeven on its own
  (rules only, net of costs). The ML code stays for that day. `catboost` is not a dependency.
- **New-trigger protocol:** screen on 2020–2024 only. 2025–2026 stay sealed as the holdout for new
  triggers (`runner_screen.py` refuses to load 2025+). Note that 2025 already shaped session_orb.

### Intraday London/NY XAUUSD parked (2026-12-25)

- **The evidence:** `runner_screen.py` found no breakeven trigger (14 configs, best +0.011R, t = 0.30).
  `eda_microstructure.py --symbol XAUUSD` (read-only microstructure; first run as
  `eda_xauusd_2020_2024.py`) shows why.
- **Where gold's drift lived:** all of 2020–2024's +5,462 bps came from overnight (19:00→01:00 UTC,
  across the 17:00 New York rollover; +2,334), Asia 01–07 UTC (+2,252) and weekends (+920). London
  plus NY 07–19 UTC returned **−172 bps** over the five years.
- **Every intraday anomaly sat below the ~1.7 bps round-trip cost:**
  - autocorrelation of −0.001 to −0.035 (15m) and −0.06 to +0.04 (1h);
  - range-break follow/fade of 1–3 bps gross;
  - the pre-AM-fix 15 minutes at −0.98 bps (t = −4.1, 5 of 5 years).
- **Capturing the drift** means holding across the rollover in a bull market: market direction, not
  a microstructure edge. FundingPips Master also closes overnight positions without the Swing add-on.
- **Next:** the same pipeline on EURUSD (2020–2024 only; 2025–2026 not downloaded), EDA before any trigger.

### Intraday XAUUSD and EURUSD closed (2026-12-26)

- **The evidence:** `report_strategies_screen.py` (rules only, 2020–2024) tested 17 rows from eight report
  strategies: gold Asian drift, ORB + RSI, Asian break in the 4H trend, COMEX last 30 minutes; EURUSD
  pre-ECB-fix short, London-fix W legs, month-end fix fade, Asian sweep + FVG. Each row was run at
  FundingPips-style costs and at 1.5× cost, against a random-entry/random-direction control.
- **Result:** four rows met the survivor rule, but the best had t = 0.85 (eur_asian_sweep_fvg 2.0R,
  +0.067R). Its edge was shorts only, while EURUSD fell −799 bps over the period, so it is read as
  bear-market beta. Of the rest, xau_asian_brk_4h was carried by 2020 and eur_monthend_fix had only
  59 trades. The 12 ML runs (logreg L2-CV + Platt and lightgbm, 24/36-month windows) all had negative
  Brier skill and AUC ≤ 0.50, none cleared the Monte Carlo gate, and taking every signal usually beat
  the models.
- **Decision:** intraday XAUUSD and EURUSD are closed. ML stays paused, 2025–2026 stay sealed, and the
  sweep-FVG short slice is not pursued. The next direction (NAS100 intraday or 4H/daily swing on the
  data on disk) is undecided.

### Track 1: BOS + retest and Asian drift (2026-12-26, `bos_retest_screen.py`)

- **XAUUSD BOS + retest: closed.** All 8 rows lost after costs: the best was −0.002R (t = −0.04), and every
  q value was 0.94.
- **XAUUSD Asian drift: closed for good.** With a 5% catastrophe stop instead of 3× the 15M ATR, gross is
  about +0.5 bps against about 1.5 bps of cost (net −0.86 / −0.28 bps at 00:00 / 01:00 UTC). The tight
  stop was not what killed it.
- **One frozen, unverified candidate: EURUSD 5m conservative BOS + retest, 13-pip floor, 2R.**
  - Result: 300 trades, +0.124R net, t = 1.79, p = 0.037 one-sided.
  - That becomes q = 0.94 across the 28 Track 1 rows. Against the random-direction control, p = 0.006.
  - Both sides made money (longs +0.089R, shorts +0.162R).
  - Status: parked as is, with zero tuning and no ML. 2025–2026 stay untouched until Track 2 (NAS100) and
    Track 3 (USDJPY) have run.
- **Tracks 2 and 3 are built, waiting for their data:** `nas100_ib_ivb_screen.py` and
  `usdjpy_gotobi_screen.py`, sharing `screen_kit.py` (a real bid/ask resolver plus Benjamini-Hochberg q
  values and the random-direction control). Both need full BID+ASK downloads.

### Five-market ATR rules (2026-12-26, `five_market_atr_screen.py`)

Five locked intraday rules, one per market, on a daily ATR(14) built from 17:00 NY days. No tuning, no ML,
2020–2024 only (2025–2026 sealed). Two have run so far:

| rule | trades | net R | t | q (2 rules) | positive years | net R at 1.5× cost | random-direction p | MDD95 |
|---|---|---|---|---|---|---|---|---|
| #1 `xau_ny_mom` | 451 | +0.113 | 2.19 | 0.015 | 4 of 5 | +0.092 | 0.002 | 9.2% |
| #4 `eurusd_fade_short` | 293 | +0.157 | 2.48 | 0.014 | 5 of 5 | +0.149 | 0.002 | 7.4% |

- Without its 10 best trades, each rule still returns +7–8%.
- **#1:** shorts carry it (+0.175R, against +0.060R for longs).
- **#4:** its same-direction time-only benchmark (sell 19:00 ET every day) makes only +0.027R.
- **Both fail the Monte Carlo gate at 0.5% risk** (MDD95 above 6%). Neither is promoted.
- **Portfolio check (`--portfolio`, read-only, rules unchanged):**
  - The two rules are uncorrelated: daily R correlation is −0.006.
  - **#1 + #4 at 0.25% risk per trade is the first full Monte Carlo PASS:** Sharpe 1.44, MDD95 5.05%,
    risk of ruin 0.000, Sharpe p5 0.84. The worst day was −0.51%, far inside FundingPips' 4% daily limit.
  - At 0.30% risk the combined book fails the drawdown gate (MDD95 6.03%).
  - #4 holds up at Asian-session costs: +0.127R at 1.5 pips all-in, +0.098R at 2.5 pips.
  - This is all in-sample on 2020–2024; 2025–2026 stay sealed.
- **Still waiting for data:** #2 NAS100, #3 USDJPY and #5 WTI (`LIGHTCMDUSD`, now in `dukascopy_ingest.py`).
  Each runs automatically once its full BID+ASK 2020–2024 Parquet files exist.

**Rules #6–#8 (added 2026-12-26).** Same shared rules: 15M bars, 0.5 ATR stop, no target, one trade per rule per day.
#7 `usdjpy_lon_trend_mom` and #8 `nas100_follow_usdjpy` (a cross-asset rule: the USDJPY signal comes from bars
that have closed by 09:00, and the stop uses NAS100's own ATR) are unit-tested and wait for USDJPY and
USATECHIDXUSD BID+ASK. #6 `xau_ny_typ_mom` has run:

| rule | trades | net R | t | q (3 of 8) | PF | positive years | net R at 1.5× cost | random-direction p | MDD95 |
|---|---|---|---|---|---|---|---|---|---|
| #6 `xau_ny_typ_mom` | 207 | +0.146 | 2.16 | 0.016 | 1.48 | 4 of 5 | +0.136 | 0.008 | 6.4% |

- **Fragile:** it returns +16.0% in total, but only **+1.3% without its 10 best trades**. 2020 alone
  averaged +0.374R per trade.
- **Shorts carry it:** shorts make +0.254R (t 2.44), longs +0.029R (t 0.34). That matches #1, and #6 was
  defined on the same XAU data, so it is not independent evidence.
- **It overlaps #1:**
  - Daily R correlation is +0.31.
  - Positions were open at the same time on 64 days, always in the **same direction** (stacked risk).
  - On those days the correlation is **+0.80**.
- **Portfolio at 0.25% risk:** #1 + #4 + #6 passes (Sharpe 1.55, MDD95 5.27%, Sharpe p5 1.08), against
  #1 + #4 at Sharpe 1.44 and MDD95 5.05%. Most of the gain sits on #1's days. Both books fail at 0.30%.
- **News exposure:** entries come between 08:15 and 10:30 ET, across the 08:30 and 10:00 US data releases, and
  the 14:00 ET exit lands on FOMC announcements. That conflicts with news-window trading restrictions on
  FundingPips Master (funded) accounts.
- **Not promoted.** The dashboard keeps #1 + #4 as the default book; #6 is listed but switched off.

### Track 2: NAS100 verdict and five-market #2 (2026-12-27)

The data: USATECHIDXUSD 2020–2024, full BID+ASK. 1,710,988 M1 bars, 0 bad bars, $0 commission. 2025–2026 stay sealed.

- **Noise-Area band+VWAP L/S (`nas100_noise_area.py`): PASS.**
  - Fixed 0.5% risk per 1R, where 1R is the 14-session daily std (there is no hard stop).
  - 1,091 trades, +0.040R, t 2.90, PF 1.30, 5 of 5 positive years.
  - Monte Carlo: MDD95 4.54%, risk of ruin 0.000, Sharpe p5 0.78.
  - Under cost stress it makes +0.036R at 1.5× the spread and +0.023R with an extra 1 bp per side.
  - All four Noise-Area variants pass at fixed 0.5% (t 2.75–3.42), so the result does not depend on which variant was picked.
  - Long-only: 558 trades, +0.054R, t 3.42, 4 of 5 years. L/S longs make +0.054R and shorts +0.025R.
  - Vol-target sizing fails every variant (MDD95 13.6–17.7%).
  - The worst trade was −1.33R and the worst day −2.61R.
- **IVB A long buy-stop, opposite-side stop (`nas100_ib_ivb_screen.py`): runner-up, not promoted.**
  - 748 trades. At 1R: +0.079R, t 2.44, 5 of 5 years. At 2R: +0.096R, t 2.47, 4 of 5 years.
  - Random-direction p is 0.002, but the multiple-testing q is 0.067 across the 18 rows, which misses 0.05.
  - The mid-range-stop versions lose.
- **IB25 (Dan Cooke) limit fade: retired.** −0.038R, t −0.86, 1 of 5 positive years; the VWAP filter changes nothing.
- **Five-market #2 `nas100_open_mom`:**
  - 485 trades, +0.102R, t 2.36, q 0.016 (the q value covers the 4 of 8 rules run so far).
  - PF 1.30, 5 of 5 positive years, +0.095R at 1.5× the spread, random-direction p 0.000.
  - Longs make +0.123R and shorts +0.077R.
  - It fails the standalone gate at 0.5% risk (MDD95 7.22%), as #1 and #4 do.

**3-market portfolio (`five_market_atr_screen.py --nas-portfolio`, read-only).** Run on 2020–2024 with 10,000 Monte Carlo paths. Each trade risks the listed % of equity per 1R. Positions may overlap, and there is no daily cap or tilt.

| book | risk % | trades/yr | total | Sharpe | worst day | MDD | MDD95 | RoR | Sharpe p5 |
|---|---|---|---|---|---|---|---|---|---|
| A: #1 + #4 | 0.25 / 0.25 | 151 | +27.0% | 1.44 | −0.51% | 3.83% | 5.05% | 0.000 | 0.84 |
| NA alone | 0.50 | 221 | +24.0% | 1.29 | −1.30% | 3.18% | 4.54% | 0.000 | 0.77 |
| B: #1 + #4 + NA | 0.25 / 0.25 / 0.25 | 371 | +41.5% | 1.87 | −0.65% | 3.66% | 4.91% | 0.000 | 1.27 |
| B: #1 + #4 + NA | 0.25 / 0.25 / 0.50 | 371 | +57.5% | 1.94 | −1.30% | 4.38% | 5.73% | 0.000 | 1.36 |
| C: #1 + #4 + NA + #2 | 0.25 × 4 | 470 | +59.9% | 1.96 | −0.90% | 3.72% | 4.83% | 0.000 | 1.55 |
| C: #1 + #4 + NA + #2 | 0.25 / 0.25 / 0.50 / 0.25 | 470 | +77.9% | 1.96 | −1.55% | 5.26% | 5.76% | 0.000 | 1.63 |

Every book passes the Monte Carlo gate and stays far inside FundingPips' 4% daily limit.

- **NAS100 is uncorrelated with the XAU and EUR rules.** Daily R correlations: #1/NA −0.05, #4/NA +0.03, #1/#2 −0.05, #4/#2 +0.04.
- **#2 duplicates Noise-Area.**
  - Daily correlation is +0.49.
  - The two were open together on 336 days, in the same direction on 334 of them (correlation +0.72), and their worst shared day was −3.61R.
  - With NA at 0.25%, adding #2 helps (Sharpe 1.87 → 1.96). With NA at 0.50%, it adds almost nothing (Sharpe 1.94 → 1.96) and deepens the worst day (−1.30% → −1.55%).
- **Caveats:**
  - The bootstrap resamples trades independently, so it understates the clustered losses of the stacked NA + #2 days.
  - The "worst day" counts realized P&L only; open losses are not included.
  - Noise-Area has no hard stop, so a gap can cost more than 1R.
  - Everything is in-sample on 2020–2024.
- **Not promoted; ML stays paused.** The Noise-Area band+VWAP trades (both L/S and long-only) appear in Mission Control. The dashboard default book stays #1 + #4.

### Books, day-level Monte Carlo, Noise-Area stop and ML (2026-12-27)

- **Books:**
  - **Book C (Noise-Area + #2 together) is dropped:** they duplicate each other, in the same direction on 334 of 336 shared days.
  - **Lead (Book B):** #1 + #4 + Noise-Area band+VWAP L/S at 0.25% each.
  - **Backup:** #1 + #4 + #2 at 0.25% each, using hard stops.
  - Mission Control has a one-click button for each book (A, B and the backup). The default book is still #1 + #4.
- **Day-level Monte Carlo:**
  - Both `five_market_atr_screen.py` (`--portfolio` and `--nas-portfolio`) and the dashboard now resample whole NY days of the book's return.
  - Every rule's P&L for a day stays together, so stacked same-day losses are kept. Flat days count, and blocks are about √(days) long (≈36).
  - **Book B passes:** MDD95 4.66%, Sharpe 1.87, Sharpe p5 1.25, worst day −0.65%, risk of ruin 0.
  - **The backup passes:** MDD95 4.19%, Sharpe 1.78.
  - Book A (#1 + #4) gives MDD95 4.82%.
  - The new method raises MDD95 only where rules stack: #1 + #6 goes from 5.40% to 5.75%.
- **Noise-Area hard stop (`nas100_noise_area_stop.py`): 1.5R is locked as the live catastrophe stop.**
  - It was hit 0 times in 2020–2024, so it costs nothing in return.
  - The largest move against an entry was 1.40R, and 99% of trades stayed within 0.95R.
  - Even a 1.0R stop is hit only 9 times, with net R unchanged at +0.040.
- **Noise-Area ML (`ml_noise_area.py`): ML stays paused; take every raw signal.**
  - Setup: walk-forward on 24- and 36-month windows; models were logreg L2-CV+Platt and LightGBM; no spread features.
  - The models carry real but small information: AUC 0.56–0.63, and Brier skill is positive in every model/window row.
  - A binary "above the training win rate" cutoff threw away trades that were still profitable (+0.004R to +0.045R).
  - Total return fell against taking every raw signal: 2023–24 sum R was 15.7–23.0 against 23.9 for raw.

### Alpha Capital Direct $2,500 and the Co-Pilot (2026-12-28, `alpha_direct_sim.py`)

- **Manual execution only.** `execution_mode` is `copilot_alert_only`: the dashboard's Live tab shows trade tickets and rule checks, you place every order in MT5, and the engine refuses `--broker mt5`.
- **Gold does not size cleanly at $2,500.** A 0.01 lot of #1 risks about 0.50% whatever the target, so Gold-free books were tested (204 rolling starts, 2020–2024, US100 at $1/pt).
- **Daily profit cap (`--profit-cap`, a fixed cap, not tuned or made dynamic).** On **EUR + #2 at 0.35% with an $18 cap**:
  - 100% of starts are payout-eligible, with 0% trailing and 0% daily breaches.
  - Net R is 88.9 against 95.2 uncapped.
  - Median time to a 15%-consistent payout is **254 days against 590 uncapped**.
  - At 0.25%, the cap barely matters for return.
- **Seven-strategy matrix (`--matrix`).**
  - Method: minute by minute; the $25 per-asset rule counts losing open positions only, plus 10-minute same-side chains; it is a hard breach.
  - **ALL7** (#1, #6, #4, #2, NA band, NA band+VWAP, IVB A 2R): Gold caused all **98 of 98** $25 breaches across 204 starts × 12 cells. Even with a cap, the never-stopped 2020–2024 account hits $25 on Gold at least once.
  - **NO_GOLD_5** (the same set without #1 and #6): **0 breaches in all 12 cells** (0.10–0.25% risk × no cap / $14.50 / $18). The best cell, 0.25% with a $14.50 cap, has a median 152 days to payout.
  - Caveat: the NAS100 rules overlap heavily, so this is not yet a leader.
- **De-duplicated books (`--mc`, `--matrix --books ... --risks ...`).** 2020–2024 book tuning is now stopped.
  - The two extra NAS100 rules in NO_GOLD_5 add trades but no Sharpe: 1.86 against 1.87 for NO_GOLD_3_NA. That confirms they are duplicates.
  - Frozen gold-free $2,500 candidates, each with a $14.50 daily cap, 100% payout-eligible and 0% breaches:
    - **NO_GOLD_3_NA** (#4 + NA band+VWAP + IVB A 2R) at **0.25%**: MDD95 4.10%, peak US100 open loss $14.80, median 207 days to payout.
    - **NO_GOLD_3_NA** at **0.30%**: MDD95 4.90%, peak US100 $17.80, 180 days.
    - **NO_GOLD_3_OPEN** (#4 + #2 + IVB A 2R) at **0.25%**: MDD95 4.98%, peak US100 $17.56, 178 days, 301 trades a year.
  - Rejected: NO_GOLD_3_OPEN at 0.30%, with a $24.75 uncapped peak and an MDD95 of 5.96%.
  - IVB A 2R will not be added to the Co-Pilot until the USDJPY Track 3 run and the $2,500 three-asset test are done.

### Prop decoupling, Pairs and Top-Down GP (2026-12-28)

- **Prop decoupling & UI.** `research/prop_sim.py` is now the firm-agnostic rules engine. It is the minute engine the
  dashboard uses, and `alpha_direct_sim.py --matrix` calls it (same results). Presets (Alpha Direct $2.5K, Alpha One,
  FundingPips 2-Step / 1-Step Flex, E8 One / Pro, Blueberry, Personal) only pre-fill editable fields; editing any field
  makes it Custom. Preset numbers come from the firms' public pages: verify them on the firm's own rulebook. KPI
  labels, Monte Carlo lines and Live Co-Pilot limit bars render from the active rules. The 2025–2026 seal is enforced
  by the API (`403`) and by the engine.
- **Pairs Trading, XAUUSD / EURUSD (`pairs_trading_screen.py`): FAIL / RETIRED.** 518 trades, gross −0.021R,
  net −0.146R, t −1.87, PF 0.82; random-direction control −0.120R (p 0.62). In prop sim it breached the single-leg
  cap on 100% of Alpha Direct starts; on FundingPips 2-Step, 79% breached max DD and 0% passed. The script stays
  available for genuinely cointegrated pairs (USA500IDXUSD, GBPUSD, XAGUSD) if they are downloaded later.
- **Top-Down Structure & Golden Pocket, XAUUSD (`topdown_structure_gp.py`): FAIL / RETIRED.** 0–3 trades in each of
  the 8 strict grid variants, all −1R. A loosened diagnostic gave 38 trades at +0.054R, t 1.08: noise. The
  losing-streak filter resets each week (confirmed).

### Track 3: USDJPY verdicts and the pre-holdout book (2026-12-30)

USDJPY 2020–2024 is on disk: 1.86M M1 bars, real BID+ASK, median spread 0.5 pip. All results below are 2020–2024
only, rules un-tuned; 2025–2026 stays sealed.

**PASS / promoted (Co-Pilot alert-only, `USDJPY.pro`):**
- **Gotobi postfix short, 20-pip hard stop** (`usdjpy_gotobi_screen.py`): 380 trades, +0.134R, t 4.45, PF 1.89,
  5/5 years, random control p 0.000. The same short on ordinary Tokyo days is flat (+0.017R, t 0.81), so the
  edge is specific to Gotobi days. Sell at the 09:55 JST (00:55 UTC, 06:25 IST) bar open, exit 10:20 JST.
- **#7 USDJPY London trend** (`five_market_atr_screen.py`): 195 trades, +0.177R, t 2.50, 5/5 years, balanced
  long / short (+0.14R / +0.22R), standalone MDD95 4.06% (passes the 6% gate).

**RETIRED:** Gotobi prefix long (+0.059R, 2024 negative, swap not modelled); #3 USDJPY breakout (+0.298R but a
+0.100R random control, i.e. the 2020–2024 USDJPY uptrend; 59.3% per-asset breach on Alpha Direct); #8 NAS follows
USDJPY (MDD95 9.2%); EURUSD/USDJPY pair (−0.054R, 16% ADF pass).

Daily correlation of the new streams with #1, #2, #4 and each other is at most 0.20 (#7 vs #3).

**Day-level Monte Carlo** (10,000 paths of whole NY days, 0.25% risk per trade, ruin −8%):

| Book | Trades/yr | Sharpe | Sharpe p5 | MDD | MDD95 | Worst day |
|---|---|---|---|---|---|---|
| EUR + #2 | 158 | 1.47 | 0.94 | 2.69% | 3.64% | −0.50% |
| EUR + #2 + #7 | 197 | 1.85 | 1.25 | 2.15% | 3.65% | −0.75% |
| EUR + #2 + #7 + Gotobi | 272 | 2.39 | 1.78 | 1.90% | 3.03% | −0.74% |
| #1 + EUR + #2 + #7 + Gotobi ($10K) | 363 | 2.51 | 1.88 | 2.63% | 3.58% | −0.98% |

**prop_sim, Alpha Direct $2.5K** (204 rolling starts). No daily, max-DD or per-asset breach in any cell:

| Book | Risk | Daily cap | Payout % | Median days to payout | Expected payout | Worst day |
|---|---|---|---|---|---|---|
| EUR + #2 + #7 | 0.25% | none / $14.50 / $18 | 98.5 / 100 / 99.0 | 354 / 230 / 299 | $115 / $84 / $101 | $14.5 |
| EUR + #2 + #7 | 0.30% | none / $14.50 / $18 | 98.5 / 100 / 100 | 320 / 237 / 262 | $134 / $90 / $112 | $22.5 |
| EUR + #2 + #7 + Gotobi | 0.25% | none / $14.50 / $18 | 100 / 100 / 100 | 316 / 207 / 261 | $121 / $85 / $102 | $22.0 |
| EUR + #2 + #7 + Gotobi | 0.30% | none / $14.50 / $18 | 100 / 100 / 100 | 284 / 184 / 234 | $140 / $89 / $112 | $27.4 |

**prop_sim, FundingPips 2-Step Std $10K** (8% / 5%, daily 5%, DD 10% static). No breach in any cell:

| Book | Risk | Phase 1 / phase 2 pass | Median days to pass | Worst day |
|---|---|---|---|---|
| EUR + #2 + #7 | 0.35% / 0.50% | 99.0 / 92.2%; 100 / 98.0% | 286 / 210 | $114 / $189 |
| EUR + #2 + #7 + Gotobi | 0.35% / 0.50% | 100 / 98.5%; 100 / 100% | 237 / 158 | $171 / $305 |
| #1 + EUR + #2 + #7 | 0.35% / 0.50% | 100 / 98.5%; 100 / 100% | 248 / 164 | $170 / $315 |
| #1 + EUR + #2 + #7 + Gotobi | 0.35% / 0.50% | 100 / 100%; 100 / 100% | 209 / 144 | $193 / $398 |

**Co-Pilot wiring.** `msle/strategies/atr_rules.py` adds the `lon_trend` (#7) and `gotobi` signal kinds. The Tokyo
calendar moved to `msle/strategies/gotobi.py`, shared with the research screen, with the 2027 holidays added; the
co-pilot refuses a year the table does not cover. The 20-pip stop is hard-coded; `max_spread_pips` (default 1.8)
gates the 09:55 JST bar. USDJPY risk and P&L are converted from JPY to USD at the stop / exit price.
`tests/test_copilot_parity.py` replays every 2020-02..2024 trade (entry, stop, exit) and every weekday in that
span (no extra signals) against the research exports.

### 2025-2026 holdout: final out-of-sample verdict (2027-01-01)

One shot, run once by `research/run_holdout_2025_2026.py --confirm-one-shot-holdout` on 2025-01-01..2026-12-29
with real BID+ASK, $5/lot commission (NAS $0) and 1.5x spread + commission stress, exactly as frozen in
`docs/holdout_freeze_2025_2026.md` (code at `adf2a13`, runner `1e41f1d`). The full, read-only report is
`research/out/holdout_2025_2026_report.md`. No parameter is tuned on this window, now or later.

**Verdicts: 15 / 15 pre-registered gates PASS.**

| Book | Rules @ risk | Sharpe | Total (1.5x) | MDD vs in-sample MDD95 | Prop rolling starts | Status |
|---|---|---|---|---|---|---|
| 1 | #4 + #2 + #7 + Gotobi @ 0.25% | 2.21 | +17.6% (+15.4%) | 2.28% vs 3.03% | Alpha $2.5K: 47 starts, 0% breach, 100% payout (both caps) | **PASS: live on Alpha Direct $2,500** |
| 2 | #1 + #4 + #2 + #7 + Gotobi @ 0.35% | 2.61 | +39.6% (+35.1%) | 3.99% vs 4.99% | FP 2-Step: eval 0.50% 100/100% pass; funded 0.35% 0% breach | **PASS: next, on a $10K account** |
| 3 | #1 + #4 + NA + #7 + Gotobi @ 0.35% | 2.32 | +33.5% (+28.9%) | 5.25% vs 6.32% | n/a | **PASS: benched in favour of Book 2** |

**Rules (6 / 6 net R > 0):**

| Rule | Trades | Win | Net R | t | PF | 2025 / 2026 | Net R 1.5x |
|---|---|---|---|---|---|---|---|
| #1 XAU Mom | 265 | 52.8% | +0.117 | 2.10 | 1.38 | +0.142 / +0.096 | +0.110 |
| #2 NAS100 | 203 | 56.7% | +0.104 | 1.63 | 1.35 | +0.143 / +0.068 | +0.102 |
| #4 EUR Fade | 136 | 47.8% | +0.079 | 0.88 | 1.20 | +0.068 / +0.093 | +0.068 |
| #7 JPY Trend | 67 | 46.3% | +0.008 | 0.07 | 1.02 | +0.212 / -0.216 | -0.002 |
| Gotobi postfix short 20-pip | 149 | 61.7% | +0.222 | 4.01 | 2.41 | +0.289 / +0.153 | +0.189 |
| NA band+VWAP L/S 1.5R | 418 | 39.5% | +0.020 | 0.73 | 1.14 | +0.005 / +0.034 | +0.017 |

Caveats: #1 is not fully unseen (XAUUSD 2025-2026 was read by the retired session_orb / ML work). #4 and NA are
positive but not significant on their own. Daily correlations are all within |0.1| except #2 / NA (0.44).

**#7 watch note.** #7 was flat out of sample (+0.008R; +0.212R in 2025, -0.216R in 2026; -0.002R at 1.5x). It
stays in Book 1 as frozen, but on live forward review: if #7's cumulative live net R falls to **-8R**, it is
switched off (`enabled: false`) pending review. This is a kill switch, not a re-tune.

**Gotobi spread check.** The fix trade enters at the 09:55 JST bar = 00:55 UTC = **06:25 IST**. Check the
USDJPY spread at 06:25 IST before every Gotobi entry; the Co-Pilot's hard check refuses above 1.8 pips
(`max_spread_pips`). Act by 06:30 IST; the trade exits at 06:50 IST (01:20 UTC). First 2027 dates: Jan 5 (Tue),
8, 15, 20, 25, 29.

**Live Co-Pilot defaults (Book 1).** `config/account_profile.json`: $2,500, daily loss 3% of the day-start balance
(`daily_loss_base: "day_start"`), 22:01 UTC reset, 5% drawdown trailing the closed-balance high and locked at the
start (`dd_mode: "trailing_closed_intraday"`, as the holdout simulated), 1% / $22 per asset, 10-min reopen
cooldown, 15% consistency, `daily_profit_cap_usd: 14.50` (at the cap: close everything, no new entries that day),
`copilot_alert_only`. `config/strategies.json` enables only #4, #2, #7 and Gotobi at 0.25%; #1 and Noise-Area are
kept, disabled, for Book 2.

### ML: shadow meta-labeler and the v2 ablation (2027-01-01, `meta_label_lab.py`)

`shadow_meta_v1` (`msle/shadow_meta.py`, `models/shadow_meta_v1.*`) scores Co-Pilot tickets log-only: 7 causal
BID features, calibrated logistic + shallow GBDT `p_win` and Huber `E[R]`, written to `data/shadow_meta_log.jsonl`
before the outcome; it never changes a lot, stop, check or approval (fail-open). Its purged walk-forward showed no
edge over Model 0 (Brier worse than the base rate; every expectancy CI spans 0).

**v2 ablation** (`meta_label_lab.py --ablation-v2`, report `research/out/ml_ablation_v2_report.md`): 84
pre-declared trials (4 feature sets: v1, + cross-asset, + structure / exhaustion, combined; x 7 sizing policies incl.
risk-neutral tier / continuous; x 3 universes: momentum #1/#2/#7, #4, Book 1) on 2,621 events, 2022-2026 purged
walk-forward + 15-split CPCV. **0 / 84** expectancy-change CIs strictly above 0; PBO 0.333 (momentum) / 0.533 (#4);
best DSR 0.114 (gate 0.95). The best candidate (v2_cross risk-neutral tier, logistic) owed its extra return to
1.026x realized risk, not expectancy per unit of risk (0.152 vs 0.149 R), with the same Alpha Direct payout time
(149.4 vs 149.6 days).

**Decision: historical ML research is closed.** Model 0 goes live untouched; `shadow_meta_v1` stays strictly
log-only until >= 200 resolved live 2027 trades (with real broker spreads) accumulate, audited by
`research/meta_label_report.py` against its frozen promotion gate.

## Command Center (Book 1 on macOS)

`scripts/run_mac_dashboard.sh` starts the dashboard under `caffeinate -i -s`; use `install` to add it as a
login LaunchAgent that restarts if it stops. Open http://127.0.0.1:8000 and the **Command Center** tab.

- **Live data on macOS.** The MetaTrader5 Python package exists only on Windows. On a Mac, run
  `scripts/run_mac_dashboard.sh mql5`, compile `MSLE_Export` in MetaEditor, and attach it to one chart.
  `mql5/MSLE_Export.mq5` is an *indicator*, and MT5 does not allow trade calls in indicators.
  - It writes quotes, account balance and equity every 2 s, and M1 bars once per new bar, into `MQL5/Files`.
  - The dashboard reads those files through `msle.copilot.FileFeed`.
  - Feed choice (`MSLE_COPILOT_FEED`, default `auto`): the MetaTrader5 package on Windows, otherwise the export
    files, otherwise the replay. The header pill shows LIVE or REPLAY, the last tick, and whether it is stale.
  - Set `MSLE_MT5_FILES` if the terminal's `MQL5/Files` is elsewhere.
  - Check with Alpha that a data-only indicator is allowed on the account.
- **Panels.** The account profile, including the master "pause new tickets" switch, and the strategy, broker
  symbol and news settings are saved through `/api/config/<name>/apply`: validated, written atomically, audited,
  and read on the next Co-Pilot pass. Manual news events are merged into `news_blackout.json` with no network fetch.
- **Tickets.**
  - Each value (symbol, side, lot, stop, suggested TP) has a Copy button. The suggested TP is the profit-cap room,
    shown only when no other position is open. The scheduled exit is shown in IST with a countdown, and a warning
    appears when red-folder news falls inside the trade window.
  - The buttons are **Accept & Mark Placed** (your actual fill price and spread), **Skip / Missed**, and
    **Close Position** (exit price and MT5's realized $).
  - The journal (`data/msle.sqlite`) is the source of truth. `data/live_state.json` is an atomic, readable copy of it.
  - A live close updates the #7 −8R monitor and appends its R to `data/shadow_meta_log.jsonl`.
- **Alerts.** You get a chime and an optional macOS banner (osascript) for each new APPROVED ticket and 5 min before
  a scheduled exit. A red FLATTEN ALL banner appears when the daily profit cap is hit.
  - Alerts fire only while a browser tab is open on the dashboard.

## Broker / prop-firm hosting

Keep FundingPips accounts **off cloud VPS / datacenter IPs and VPNs**. Run them from a residential
machine with a stable home IP and region.

- **The rule:** FundingPips' official Help Center (owner-checked 2026-12-25) explicitly prohibits
  connecting through a VPN or VPS while accessing the trading account. It allows a personal EA with
  proof of ownership; this repo's Git history is ours. Some third-party sites still say VPS is
  allowed with a whitelisted static IP, but the Help Center wording governs. Re-check it before
  each new account, because firm rules change.
- **The Windows VPS deployment** is for a plain broker demo, or a firm that explicitly allows VPS use.

## Weekly training on Google Colab

Heavier retraining runs on Colab until the hardware is upgraded. `research/colab_train.ipynb` is
self-contained:

1. **One-time:** upload `research/data/xauusd_m1_*.parquet` to `MyDrive/MSLE/data/`. If the repo
   is private, add a Colab secret `GITHUB_TOKEN` (read access to this repo).
2. **Each weekend:** open the notebook in Colab and run all cells. It mounts Drive, clones or pulls
   `xauusd-v1`, installs `.[research]`, optionally appends new Dukascopy days to the Drive data
   (`UPDATE_DATA`). With `COMPARE = True` it first runs a walk-forward + Monte Carlo for every
   trigger × timeframe × spread in the `COMPARE_*` lists and prints one table (saved as
   `compare.csv`). Then it runs `walk_forward.py` → `monte_carlo.py` → `export_onnx.py` on the Drive
   files for `TRIGGER` / `TIMEFRAME` / `SPREAD_OVERRIDE` (None = config).
3. **Review** the printed summary: out-of-sample metrics for every signal vs model-filtered, the
   Monte Carlo gate, and per-fold AUC. The notebook writes
   `MyDrive/MSLE/runs/<UTC time>/{challenger.onnx, metadata.json, wfo_summary.json, wfo_trades.parquet, monte_carlo.json, compare.csv}`.
4. **Promote locally:** if the gate passed and the challenger beats the champion, copy the run's
   `challenger.onnx` → `models/champion.onnx` and `metadata.json` → `models/metadata.json`, then
   commit. You can also set `PROMOTE = True` in the notebook to apply the same gate against the
   committed champion. The notebook never pushes to GitHub.

The notebook clones from GitHub, so push `xauusd-v1` before the first run.

Dukascopy spreads (median ~0.5 on XAUUSD) are wider than a raw-spread prop account's, so
research costs are conservative on purpose: a model that survives 0.5 has margin on the
live account. The account sim leaves out the absolute spread gate (35 points would reject every
Dukascopy bar). `MAX_SPREAD_POINTS` gets tuned after the Phase 3 demo measures the real broker spread.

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
- **News:** no entries from 5 min before to 5 min after each event in `config/news_blackout.json`
  (gate 2). With `flatten: true`, positions are also closed `flatten_lead_min` before the window.
  After `valid_until`, every entry is refused, so a calendar that hasn't been updated blocks trading
  instead of allowing it. The shipped file is a template that has already expired: fill it in before a demo.
- **Hard flatten:** 20:30 UTC. Outside session open → flatten time, any position is closed
  (this also covers weekends and a restart after the cutoff).

## Running the engine

```bash
python -m msle.engine --broker mock --no-telegram      # Mac: MockMT5 random walk, NullStrategy
python -m msle.engine --broker mock                    # same, with Telegram from .env
python -m msle.cli status                              # journal state, engine heartbeat
python -m msle.cli reset-kill --reason "..."           # engine stopped; asks to confirm
python -m msle.cli reset-daily-lock --reason "..."     # re-locks at once if still below the floor
python -m msle.cli news                                # calendar validity and the next events
```

Telegram accepts commands only from `TELEGRAM_CHAT_ID`: `/status` and `/kill <reason>`. There is
no reset over Telegram. Fills, closes, locks, kills and engine errors are pushed as they're
journaled. Open positions keep their server-side SL/TP when the engine stops.

## Before going live

- Set `initial_balance` to the evaluation account's starting balance.
- Fill `config/news_blackout.json` with the firm's high-impact events and a real `valid_until`.
- `--broker mt5` (`engine.connect_mt5`) has not run yet. Its first run is on a broker demo; see
  "Broker / prop-firm hosting" before connecting a FundingPips account from a VPS.
- Confirm the firm's reset time and timezone, and change `day_reset_*` if it differs.
- Check the broker's XAUUSD contract size, commission and filling mode (`ORDER_FILLING_IOC`
  default in `Executor`) on the demo account.
