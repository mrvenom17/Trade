# Holdout freeze: 2025-01-01 .. 2026-12-29 (one shot)

freeze_commit: adf2a137cd7eeb6f4d8506ea6144cf92cb8e9abc
frozen_on: 2026-12-30 (before any 2025+ EURUSD, USATECHIDXUSD or USDJPY data was downloaded)

This file pre-registers the rules, books, costs and pass/fail gates of the one-shot out-of-sample test. It is
committed before the holdout is run. `research/run_holdout_2025_2026.py` refuses to run unless this file is
committed and unmodified, and unless every rule-defining file below is byte-identical to `freeze_commit`. After a
2025+ result has been seen, no rule, parameter, book, risk, cost or gate changes. ML stays paused.

## Window and data

- **Holdout:** trades whose NY trading day (Gotobi: Tokyo date) falls on 2025-01-01 .. 2026-12-29 inclusive.
- **Warm-up:** M1 bars from 2024-11-01 feed signal inputs only (ATR(14), the 10-day SMA, the 14-session daily
  volatility). No trade before 2025-01-01 enters any statistic.
- **Data:** Dukascopy M1 with real BID+ASK for XAUUSD, EURUSD, USATECHIDXUSD and USDJPY. The 2024 XAUUSD and
  EURUSD warm-up bars are bid-only; they get the in-sample fixed spread (0.25 / 0.15 pip), which only affects
  inputs, never a holdout fill.
- **Costs (same model as 2020–2024):** real spread, plus the in-sample commissions: $5 per lot round trip on
  XAUUSD, EURUSD and USDJPY, and $0 on USATECHIDXUSD. Commission is kept, not set to $0, so the holdout is
  like-for-like with the in-sample MDD95 it is compared against. Dukascopy's raw spread with no commission would
  understate a retail account's cost.
- **Stress:** 1.5x the spread around mid, plus 1.5x commission (the in-sample stress definition).
- **The holdout runner must pass a data audit first:**
  - full BID+ASK on every 2025/2026 bar;
  - coverage from 2025-01-02 to 2026-12-29;
  - at most 5 weekdays with no bars outside Dec 25 / Jan 1;
  - bad OHLC or negative-spread bars ≤ 0.1%;
  - the median spread in each rule's entry window ≤ 3x its in-sample reference (2024 real spread for
    USATECHIDXUSD and USDJPY, the modelled fixed spread for XAUUSD and EURUSD).
- **Known contamination:** XAUUSD 2025 was the research set of the retired session_orb / Stage A / ML work, and
  `ml_stage1.py` read XAUUSD 2026 (README, 2026-12-24). #1 XAU Mom was screened on 2020–2024 only, but its
  holdout is not fully unseen at the researcher level. It is reported, and it counts in the gates, but it is the
  weakest evidence in the set. EURUSD, USATECHIDXUSD and USDJPY 2025–2026 have never been downloaded.

## The 6 frozen rules

All rules are rules only, with no ML and no target. Times are America/New_York except Gotobi (Asia/Tokyo; Japan
has no DST). Code is as in `freeze_commit`.

| Id | Rule | Definition (research code) |
|---|---|---|
| #1 | XAU Mom (`xau_ny_mom`) | XAUUSD: move = mid(02:00) - mid(20:00 prev eve). \|move\| > 0.20 x ATR(14): market in its direction at 02:00, stop 0.5 x ATR, exit 12:00 (`five_market_atr_screen.py`, rule 1). |
| #2 | NAS100 (`nas100_open_mom`) | USATECHIDXUSD: the same with 09:00 / 10:00, exit 15:30. NYSE holidays and 13:00 early closes skipped (rule 2). |
| #4 | EUR Fade (`eurusd_fade_short`) | EURUSD: ref = last mid close before 17:00 prev eve. The first 15M close 19:00 prev eve – 02:00 above ref + 0.25 x ATR: sell the next open; below ref - 0.25 x ATR first cancels. Stop 0.5 x ATR, exit 11:00 (rule 4). |
| #7 | JPY Trend (`usdjpy_lon_trend_mom`) | USDJPY: ref = prior NY close; trend = ref vs SMA10 of daily closes. The first 15M close 03:00–06:00 beyond ref ± 0.5 x ATR in the trend's direction: market at the next open; against the trend cancels. Stop 0.5 x ATR, exit 11:00 (rule 7). |
| G | Gotobi postfix short, 20-pip stop | USDJPY, Gotobi days (`msle/strategies/gotobi.py`, the 2020–2027 holiday table): sell at the 09:55 JST (00:55 UTC) M1 open (bid), stop the fill + 20 pips, exit 10:20 JST (`usdjpy_gotobi_screen.py`, "20-pip stop"). |
| NA | NA band+VWAP L/S, 1.5R stop | USATECHIDXUSD Noise-Area (`msle/strategies/noise_area.py`, Params(vwap_entry=True): lookback 14, 30-min decisions 10:00–15:30, flat 16:00). 1R = the prior 14 sessions' daily std x entry mid. Hard stop at 1.5R (`nas100_noise_area_stop.stopped`, k = 1.5), $0 commission. |

ATR(14) = the mean true range of the 14 completed NY days (17:00–17:00) before the day. At most one trade per rule
per day, except NA, which takes every position change.

**Pre-registered calendar fact:** 2025-01-09, when the NYSE was closed for the national day of mourning, is
excluded for #2 and NA. It is a one-off closure that the rule-based NYSE calendar does not list.

**Excluded from every book (retired or duplicate):**
- #3, #6 and #8;
- NA band L/S and the long-only variants;
- Gotobi time exit and Gotobi prefix long;
- NAS100 IB / IVB A and B;
- Pairs (XAU/EUR, EUR/JPY) and Top-Down GP.

## The 3 frozen books

Every rule in a book risks the same % of equity per 1R. Fixed fractional; positions of different rules may
overlap.

| Book | Account | Rules | Risk | Prop rules |
|---|---|---|---|---|
| Book 1 | $2.5K Alpha Direct, gold-free | #4 + #2 + #7 + G | 0.25% | `prop_sim` preset "Alpha Direct $2.5K", daily_loss_base = day_start; no daily cap, and a $14.50 daily profit cap |
| Book 2 | $10K FundingPips 2-Step Std | #1 + #4 + #2 + #7 + G | 0.50% eval, 0.35% funded | preset "FundingPips 2-Step Std", daily_loss_base = day_start; eval = 2 phases at 0.50%; funded = eval_phases 0 at 0.35% |
| Book 3 | $10K Noise-Area alt | #1 + #4 + NA + #7 + G | 0.35% | portfolio gates only (no prop preset pre-registered) |

## Pre-registered gates

Evaluated on the holdout trades only:

| Gate | Definition | Book 1 | Book 2 | Book 3 |
|---|---|---|---|---|
| G1 Sharpe | annualised net Sharpe of daily book returns (flat weekdays count, x √252; `five_market_atr_screen.combine`) ≥ 1.0 | ≥ 1.0 | ≥ 1.0 at 0.35% | ≥ 1.0 |
| G2 stress | book total return at 1.5x stress > 0 | > 0 | > 0 at 0.35% | > 0 |
| G3 prop | 0% of rolling Monday starts breach the daily loss, max DD or per-asset limit, at funded risk | both cap variants | funded 0.35% | n/a |
| G4 drawdown | continuous OOS MDD ≤ in-sample MDD95 at the same risk | ≤ 3.03% | ≤ 4.99% | ≤ 6.32% |
| G5 breadth | ≥ 4 of the 6 rules with net R > 0 (base cost) | shared | shared | shared |

A book **PASSES** only if every applicable gate passes, G5 included. Book 2's eval pass rate at 0.50% is reported,
not gated. A rule with fewer than 10 holdout trades is reported but not judged on its own.

## In-sample references (2020–2024, recorded before the holdout)

| Rule | Trades | Win | Net R | t | PF | Net R at 1.5x |
|---|---|---|---|---|---|---|
| #1 | 451 | 0.486 | +0.113 | 2.19 | 1.30 | +0.092 |
| #2 | 485 | 0.548 | +0.102 | 2.36 | 1.30 | +0.095 |
| #4 | 293 | 0.536 | +0.157 | 2.48 | 1.43 | +0.149 |
| #7 | 195 | 0.549 | +0.177 | 2.50 | 1.55 | +0.166 |
| G | 380 | 0.597 | +0.134 | 4.45 | 1.89 | +0.104 |
| NA (1.5R stop, never hit 2020–2024) | 1091 | 0.424 | +0.040 | 2.90 | 1.30 | +0.036 |

| Book | Risk | Trades/yr | Sharpe | Sharpe p5 | MDD | MDD95 (10,000-path day-level MC) | Worst day |
|---|---|---|---|---|---|---|---|
| Book 1 | 0.25% | 272 | 2.39 | 1.78 | 1.90% | 3.03% | −0.74% |
| Book 2 funded | 0.35% | 363 | 2.51 | 1.88 | 3.67% | 4.99% | −1.38% |
| Book 2 eval | 0.50% | 363 | 2.51 | 1.88 | 5.22% | 7.08% | −1.96% |
| Book 3 | 0.35% | 484 | 2.60 | 1.94 | 4.13% | 6.32% | −1.09% |

**Warnings:** in-sample, Book 2 at 0.50% (MDD95 7.08%) and Book 3 at 0.35% (6.32%) already fail the screens'
standard 6% MDD95 Monte Carlo gate. These books were chosen anyway; that is recorded here, not changed.

In-sample prop_sim (204 rolling starts, daily_loss_base = day_start):
- **Book 1:** 100% payout, 0% breaches, both cap variants. Median 316 days to payout uncapped, 207 with the
  $14.50 cap. Worst day $22.0.
- **Book 2 eval at 0.50%:** 100% pass both phases, median 144 days.
- **Book 2 funded at 0.35%:** 0% breaches, worst day $192.7.

## Frozen files (the runner compares them with freeze_commit)

`research/five_market_atr_screen.py`, `research/usdjpy_gotobi_screen.py`, `research/nas100_noise_area.py`,
`research/nas100_noise_area_stop.py`, `research/screen_kit.py`, `research/prop_sim.py`, `research/backtest.py`,
`research/monte_carlo.py`, `python/msle/strategies/`, `python/msle/features.py`, `config/research.json`.

## Protocol

1. Commit this file (done when it is in git), then the runner and its tests. The runner's dry-run reproduces
   the 2023–2024 research trades exactly, using the same code path it runs on the holdout.
2. Download and audit 2025–2026 (`--audit-only`; the audit reads data quality, never returns).
3. Run once: `research/run_holdout_2025_2026.py --confirm-one-shot-holdout`. It writes
   `research/out/holdout_2025_2026_report.md` read-only, with trade files in `research/out/trades_holdout/`, and
   refuses to run again while that report exists.
4. Commit the report as it is. Whatever it says, the rules, books and gates above are not re-tuned. The
   dashboard and the screens stay sealed to 2025+.
