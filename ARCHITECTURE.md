# MSLE v3 architecture (v1: single process)

## Planes

- **Research (macOS):** offline data, labeling, training, Monte Carlo, ONNX export (Phase 2).
- **Live (Windows VPS):** one Python 3.12 asyncio process next to the MT5 terminal (Phase 3).
  No public ports. The process must not train, backtest or do anything else heavy.

## Live flow

```
MT5 tick ──► engine loop ──► gatekeeper.on_tick(tick) + gatekeeper.supervise(now)
                 │
                 └─ bar close ─► strategy (pure) ─► OrderIntent ─► gatekeeper.submit(intent, now)
                                                                    │  6 gates
                                                                    ▼
                                                              executor.send() ─► MT5 bracket order
```

Strategies return `OrderIntent`s and cannot import the broker. Only the gatekeeper calls the
executor. The broker surface is the `MetaTrader5` module's own function names
(`account_info`, `symbol_info(_tick)`, `positions_get`, `orders_get`, `history_deals_get`,
`order_check`, `order_send`). The live adapter is therefore the module itself, and `MockMT5`
stands in for it in tests.

Every gatekeeper method takes `now` instead of reading a clock.

## Gates (in order)

1. **State:** not killed, state is `ARMED`, intent younger than `max_intent_age_s`, well-formed.
2. **Session:** inside a London window and outside the rollover blackout.
3. **Drawdown:** equity above `max(daily_floor, overall_floor)`.
4. **Tilt:** consecutive losses below the cap.
5. **Spread:** ≤ `max_spread_points` and ≤ `spread_median_mult` × rolling median (after warm-up).
6. **Sizing:** flat with no pending orders, stop within the ATR bounds and the broker stops level,
   Kelly edge > 0 when a probability is given. Volume = min(risk budget, drawdown headroom at
   `sl_slippage_mult`), floored to the volume step, ≥ `volume_min`.

## State machine (`supervise(now)`, every tick / ≥ 1 Hz)

```
INIT ─start()─► reconcile positions ─► resting state
resting state = KILLED      if kill_reason
              | LOCKED_DD   if daily lock for this trading day
              | IN_POSITION if any position on the symbol
              | ARMED       if in session and not in rollover
              | SLEEP       otherwise
FLATTENING: kill, daily lock, or flat_required(now) with positions/orders open.
            One flatten pass per supervise() call, repeated until flat.
```

- **Trading day:** starts at `day_reset_time` in `day_reset_tz` (17:00 New York). At the first
  `supervise()` of a day: baseline = max(balance, equity), consecutive losses = 0, and the daily
  lock lapses. A baseline taken more than 120 s after the reset is journaled with `exact=false`.
- **Closes:** tickets that disappear from `positions_get` are priced from `history_deals_get`
  (profit + commission + swap + fee) and drive the loss streak.
- **Persistence:** day, baseline, loss streak, daily lock, kill reason and known tickets are
  saved to SQLite on change. A restart picks them up, and `start()` adopts any position it finds.

## Executor

- Market deal with absolute `sl`/`tp` from the current quote, `magic`, comment = intent id.
- `order_check` first. Requote / price-changed / no reply → check for a position carrying the
  intent id before resending, so a lost reply never doubles the position. Other retcodes: give up.
- `flatten_all`: delete pending orders, close every position on the symbol at market. One pass;
  the gatekeeper retries.

## Journal (SQLite, WAL, autocommit)

`events(ts, kind, data)` — kinds: `decision`, `fill` (with slippage), `exec_retry`, `exec_error`,
`flatten`, `closed`, `lock`, `kill`, `kill_reset`, `day_reset`, `reconcile`, `state`.
`state(k, v)` — the gatekeeper's persisted fields.

## Research pipeline (macOS)

```
Dukascopy M1 bid/ask ─► 5M/15M mid bars ─► features (msle/features.py) ─► Stage A signals in session
        │                                                                      │
        └──── triple barrier on M1 bid/ask (next open or pullback limit, SL first on ties) ◄─┘
                                         │
             purged/embargoed WFO (6mo train → 1mo test) ─► OOS trades ─► account sim (gatekeeper rules)
                                         │                                       │
                  final fit on latest 6mo ─► challenger.onnx + json ◄── Monte Carlo gate ─► --promote
```

- **Parity:** research and live call the same `bar_features` and `strategies/displacement.py` triggers.
  With `context=True` the live window must span `CONTEXT_WARMUP_DAYS` (22) trading days of bars (tested). Values at bar t
  use only bars ≤ t, and the last `WARMUP_BARS` (600) bars reproduce full-history values (both tested).
- **Features (`FEATURES` order):** side, body/ATR, bar efficiency, GK vol (20), GK vol ratio (20/100),
  spread/ATR, session-VWAP z (resets 17:00 NY; volume-0 falls back to equal weight), sin/cos of the
  UTC close minute, distance to the nearest unmitigated bullish / bearish Order Block (±10 ATR cap
  when none). Tick velocity waits for captured MT5 ticks.
- **Labels:** 1 = TP before SL. SL / vertical (60 min, or the hard flatten if sooner) = 0. r_net = R after
  spread and commission ($7/lot = 0.07/oz).
- **Purge:** a training event is dropped unless its label window ends before test start − 24 h.
- **Threshold:** maximises mean net R on the last 20% of training (purged), with at least `min_val_trades`.
- **Promotion:** MC gate (≥ 100 OOS trades, MDD95 ≤ 6%, P(touch −8%) ≤ 5%, Sharpe 5th pct > 0),
  then net EV, PF and MDD95 better than the current champion's stored figures.
