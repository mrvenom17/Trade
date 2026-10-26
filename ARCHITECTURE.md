# MSLE v3 — Architecture

## 1. Core stack

| Concern | Choice |
|---|---|
| Runtime | Python 3.12, a single process with one **uvloop** event loop |
| Market data / orders | Zerodha Kite: `KiteTicker` WebSocket and `KiteConnect` REST |
| Hot state | Pre-allocated **numpy ring buffers**: 65,536 ticks and 32,768 bars, written in place with no per-tick allocation |
| Numerics | numpy, plus **numba** `@njit` kernels for the gate, sizing, Lee-Ready and the Kalman filter, all shared with the backtester |
| Durable state | **DuckDB** write-ahead log. Every write runs via `asyncio.to_thread` behind one `asyncio.Lock`. |
| Research | **polars** load/feature pipeline plus a numba execution kernel (`scripts/backtest.py`) |

There is no IPC layer. The previous C++/ZeroMQ/FlatBuffers stack was removed.

## 2. Process layout

```
KiteTicker thread ──call_soon_threadsafe──▶ Engine.on_ticks        Lee-Ready → bar accumulators, mark-to-market
                                           │
event loop ── bar_clock (every BAR_SECONDS) ▶ _append_bar → _update_models → decide() → EMS.submit()
          ├── EMS.poll_loop (1 s)          ▶ kite.orders() → fills → WAL + Engine.on_fill · timeouts
          └── token_watch (30 s)           ▶ new access token → restart ticker
blocking Kite REST and DuckDB calls run in asyncio.to_thread
```

Startup order (`amain`):
1. Open the WAL and read the active kills. If `LEASE_LOCK` is set, the engine refuses to start.
2. Resolve the nearest non-expiring future from the instrument dump. `lot_size` and `tick_size` come from Kite.
3. Cancel our working orders and book any fills the WAL missed.
4. Reconcile the position.
5. Rebuild today's P&L and high-water mark from the WAL.
6. Backfill `WARMUP_DAYS` of bars over REST.
7. Start the ticker.

## 3. Ingestion: the bar synthesizer

Each `MODE_FULL` tick carries LTP, cumulative volume and 5-deep depth.
- **Trade detection:** traded quantity is the increase in `volume_traded` since the previous tick.
- **Lee-Ready classification** (`lee_ready`):
  1. Quote rule first, against the best bid/ask of the 5-deep snapshot: above the mid is a buy, below is a sell.
  2. At the mid: tick rule. An uptick is a buy and a downtick a sell; a zero tick inherits the last non-flat direction.
  3. If the snapshot is more than 1 s older than the trade, the quote rule is skipped and the tick rule is used.
- **Bars:** OHLC, volume, **CVD** (the sum of signed volume over the bar), and the intraday VWAP, which resets each session. Bars close on a wall-clock timer.
- **REST patches:** bars backfilled after a disconnect, and the warm-up bars, have no ticks. Their CVD is estimated by bulk-volume classification: `V · (2Φ(r/σ) − 1)`.

## 4. Quantitative models (`engine.py`, causal, refit every 250 bars)

**Volatility: HAR-Bar-RV on Garman-Klass**
- Garman-Klass variance per bar: `σ²_GK = ½ ln(H/L)² − (2ln2 − 1) ln(C/O)²`.
- The forecast is an OLS HAR regression over the last `HAR_FIT_BARS`: `σ̂²ₜ₊₁ = b₀ + b₁RV₁ + b₅RV₅ + b₂₂RV₂₂`, using 1-, 5- and 22-bar averages.
- Positivity floor: `max(σ̂², 0.25·RV₂₂)`.

**OU displacement**
- `dₜ = ln(Cₜ / VWAPₜ)`.
- An AR(1) within each session gives `b`. The half-life is `−ln2 / ln b`, and the stationary standard deviation is `σ_OU = σ_ε / √(1 − b²)`.
- The feature is `d / σ_OU`.

**Alpha: Kalman filter**
- Features: `xₜ = [CVD z-score (22 bars), d/σ_OU]`.
- The filter is a time-varying-coefficient regression `y = x·β + v`, where `y` is the realised `HORIZON_BARS`-bar log return and `β` follows a random walk.
- Measurement noise is `R = H·σ̂²`, and the random-walk variance is `Q = KALMAN_Q·R`.
- Updates use the features from `H` bars earlier, and only within the same session.
- Expected drift: **`α̂ₜ = xₜ·β`**, the expected H-bar log return.

**RegimeDetector** (`config/event_calendar.json`)

| Condition | Effect |
|---|---|
| Budget, election, NSE holiday, or special-session day | Halts new entries all day |
| RBI MPC decision day | Halts new entries until 11:00 IST |
| India VIX > `VIX_HALVE` (18) | Halves the VaR limit |

A halt still lets the engine reduce or flatten a position. It never adds to one or flips it.

## 5. Risk and execution

**Dual friction gate** (`leg_cost`, `friction_gate`, in ₹, per order of Q units at price P)

| Component | Rate |
|---|---|
| Brokerage | `min(₹20, 0.03%)` |
| GST | 18% on brokerage + exchange charge + SEBI fee |
| Exchange charge | 0.0019% |
| SEBI fee | ₹10 per crore |
| STT | **0.02% on the sell leg** (futures, after Oct 2024); charged on maker and taker sells alike |
| Stamp duty | 0.002% on the buy leg |
| Taker extra | ½ spread + 1 tick (₹0.05) of slippage per unit |
| Adverse selection | `0.5 · spread · max(1, σ_bar / σ_22) · Q` |

The decision compares the expected edge, `|α̂|·P·Q`, with round-trip costs:
- If the edge exceeds the taker round trip, cross with a marketable limit order.
- Otherwise, if it exceeds the maker round trip plus adverse selection, place a passive order at the near touch.
- Otherwise, hold.

At P = 25,000, one 65-unit lot costs about ₹481 round trip as a maker, of which STT is ₹325.

**Inventory** (`target_lots`)
- Mean-variance target: `q₀ = α̂ / (γ σ̂²_H)`. The weight is converted to lots against `CAPITAL` and clipped to `min(MAX_LOTS, VaR lots)`, where VaR lots are `VAR_LIMIT / (1.645 σ_H P · lot)`.
- Intraday decay follows the Almgren-Chriss / Cartea-Jaimungal liquidation trajectory, truncated toward zero:
  `q*(t) = ⌊q₀ · sinh(κ(T−t)) / sinh(κT)⌋`, on the 09:15 → 15:15 clock.
- The position is exactly 0 at 15:15. `DECAY_KAPPA` = 0 (the default) gives the linear `(T−t)/T`; κ > 0 front-loads the unwind.
- Increases go through the friction gate. Reductions are passive, or taker when forced (15:15, a kill switch, or a halt while carrying a position).

**Drawdown kill switch**
- Equity is marked on every tick: cash − estimated costs + position × LTP.
- If `HWM − equity > MAX_DRAWDOWN`:
  1. `kill_state` gets a `DRAWDOWN` row, followed by a DuckDB `CHECKPOINT`.
  2. All working orders are cancelled.
  3. The position is flattened with taker orders.
- The kill survives restarts: the engine comes back in flatten-only mode. It can be cleared only with `--reset-kill` between 09:00 and 09:15 IST.

## 6. Execution router (`ems.py`)

| Mechanism | Behaviour |
|---|---|
| Order type | LIMIT only. "Taker" means touch ± 1 tick, so market-protection behaviour never applies. |
| Slicing | Children are capped at `FREEZE_QTY − 1`, rounded to whole lots. A freeze-quantity `InputException` halves the slice and retries. |
| Passive timeout | After `PASSIVE_TIMEOUT_S` (default 7 s), `Engine.reevaluate()` runs the gate again on the unfilled quantity. HOLD cancels the order; MAKER or TAKER modifies its price. |
| Modification cap | When `mod_count` reaches 7, the order is cancelled and a fresh one placed, staying clear of Kite's 10-modification rejection. |
| 429 / 5xx / transport errors | Exponential backoff, 0.5 s doubling up to 5 tries. A `place_order` that times out is matched by its unique `tag` and adopted, never placed twice. |
| Margin rejection | Matched on message text, whether raised or seen as a `REJECTED` status. It halts entries, writes a `MARGIN` kill and fires the webhook. |
| Token failure | Halts entries and fires the webhook. `token_watch` resumes when a new token file appears. |

## 7. Resilience and recovery

- **Crash restart**
  1. Cancel our working orders (tag prefix `msle`) and book fills Kite has that the WAL lacks.
  2. Poll `positions()` at 0, 2, 6 and 14 s (backoff of 2 s, 4 s and 8 s) to ride out API replication lag.
  3. If the WAL and broker positions still disagree, write a `LEASE_LOCK` kill, fire `HALT_WEBHOOK_URL` and exit. The engine won't start again until a person reconciles and resets it.
- **Mid-session disconnect**
  - New entries are blocked while the ticker is down.
  - On reconnect, the engine backfills missing bars over REST and reconciles again.
  - A mismatch hard-locks the engine: no orders at all, rather than flattening a position it can't trust.
- **Re-login:** Kite tokens expire daily. The engine watches `KITE_TOKEN_FILE` and restarts the ticker when it changes.

## 8. WAL schema (`wal.py`)

`parent_orders`, `child_orders` (with `mod_count`), `fills`, `kill_state` (`DRAWDOWN`, `MARGIN`, `LEASE_LOCK`), and `session` (daily HWM). The position equals the signed sum of fills for the symbol.

## 9. Walk-forward backtester (`scripts/backtest.py`)

1. **Data:** polars loads 1-minute futures bars, converts them to IST and keeps 09:15–15:29.
2. **Features:** session VWAP, Garman-Klass variance and bulk-volume-classification CVD.
3. **Windows:** 6 months of training, then 1 month of testing, rolled forward one month at a time. In each window:
   - HAR and OU are fitted on the training months.
   - The Kalman filter warms up through training and keeps learning through the test month.
   - γ is chosen by training Sharpe from `--gammas`.
4. **Execution model:** the strategy decides at bar t and acts in bar t+1.
   - Taker orders fill at the next bar's open and pay the full taker cost.
   - Maker orders fill only if the next bar trades through their price.
   - Square-root impact `k·σ·P·√(Q/V)·Q` is added to every fill.
   - The drawdown kill switch is re-armed each session.
5. **Output:**
   - Per-window table.
   - Walk-forward out-of-sample Sharpe from daily P&L × √252.
   - Max drawdown.
   - Capacity: positions are scaled ×1…×256, and the report shows where Sharpe falls to half.

The cost, gate, sizing, decay and model functions are imported from `engine.py`, so the live engine and the backtest share one implementation.

Not modelled in the backtest: regime halts (no VIX or calendar history), queue position for maker orders, and contract rolls. The input must already be a continuous series.
