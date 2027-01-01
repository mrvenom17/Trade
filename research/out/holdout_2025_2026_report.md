# Holdout report: 2025-01-01 .. 2026-12-29

generated: 2027-01-01T16:00:26+00:00
freeze_commit: adf2a137cd7eeb6f4d8506ea6144cf92cb8e9abc
manifest_sha256: 0af6c7767e2444b4a907433b9b35e9d6c8b9f6458971895676d276d334ef9cd6
runner_commit: 1e41f1d0d972bb721caea9cdfb35748173f425bb
head: 1e41f1d0d972bb721caea9cdfb35748173f425bb
data_sha256: {'xauusd_m1_2024.parquet': '46aafcf6b77e05ac', 'xauusd_m1_2025.parquet': 'dac628e48a003bbd', 'xauusd_m1_2026.parquet': '86bc2e5dd9a9807f', 'eurusd_m1_2024.parquet': '69bc6a9192696ec3', 'eurusd_m1_2025.parquet': '0d27b6188e165ac7', 'eurusd_m1_2026.parquet': '74d5b0509f4460c3', 'usatechidxusd_m1_2024.parquet': 'fcf10680494a8aa7', 'usatechidxusd_m1_2025.parquet': '0163a64fffb7ca58', 'usatechidxusd_m1_2026.parquet': '9da63807baadc264', 'usdjpy_m1_2024.parquet': '88f387ea1711f961', 'usdjpy_m1_2025.parquet': '522fe79d44439c8c', 'usdjpy_m1_2026.parquet': '134bc8e1175d33d2'}

Costs: real BID+ASK spread + in-sample commission ($5/lot XAU, EUR, JPY; $0 NAS); stress 1.5x spread and commission. Rules and books exactly as docs/holdout_freeze_2025_2026.md.

## Verdict

- **Book 1: PASS**
- **Book 2: PASS**
- **Book 3: PASS**

## Gates

| book | gate | value | result |
|---|---|---|---|
| Book 1 | G1 Sharpe >= 1.0 | 2.21 | PASS |
| Book 1 | G2 total at 1.5x > 0 | +15.43% | PASS |
| Book 1 | G4 MDD <= in-sample MDD95 | 2.28% vs 3.03% | PASS |
| Book 1 | G3 0% breaches (Alpha Direct $2.5K, 0.25%, no cap) | 0.0% of 47 starts | PASS |
| Book 1 | G3 0% breaches (Alpha Direct $2.5K, 0.25%, $14.50 cap) | 0.0% of 47 starts | PASS |
| Book 1 | G5 >= 4/6 rules net R > 0 | 6/6 | PASS |
| Book 2 | G1 Sharpe >= 1.0 | 2.61 | PASS |
| Book 2 | G2 total at 1.5x > 0 | +35.09% | PASS |
| Book 2 | G4 MDD <= in-sample MDD95 | 3.99% vs 4.99% | PASS |
| Book 2 | G3 0% breaches (FundingPips 2-Step funded, 0.35%) | 0.0% of 47 starts | PASS |
| Book 2 | G5 >= 4/6 rules net R > 0 | 6/6 | PASS |
| Book 3 | G1 Sharpe >= 1.0 | 2.32 | PASS |
| Book 3 | G2 total at 1.5x > 0 | +28.92% | PASS |
| Book 3 | G4 MDD <= in-sample MDD95 | 5.25% vs 6.32% | PASS |
| Book 3 | G5 >= 4/6 rules net R > 0 | 6/6 | PASS |

## Rules

| rule | id | trades | win | gross_R | net_R | sum_R | t | p | pf | ev_2025 | ev_2026 | n_2025 | n_2026 | net_R_1.5x | judged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| #1 XAU Mom | #1 | 265 | 0.528 | 0.147 | 0.117 | 31.021 | 2.104 | 0.018 | 1.384 | 0.142 | 0.096 | 122 | 143 | 0.110 | True |
| #2 NAS100 | #2 | 203 | 0.567 | 0.111 | 0.104 | 21.185 | 1.629 | 0.052 | 1.349 | 0.143 | 0.068 | 98 | 105 | 0.102 | True |
| #4 EUR Fade | #4 | 136 | 0.478 | 0.102 | 0.079 | 10.752 | 0.883 | 0.189 | 1.199 | 0.068 | 0.093 | 77 | 59 | 0.068 | True |
| #7 JPY Trend | #7 | 67 | 0.463 | 0.028 | 0.008 | 0.516 | 0.069 | 0.473 | 1.021 | 0.212 | -0.216 | 35 | 32 | -0.002 | True |
| Gotobi postfix short 20-pip | G | 149 | 0.617 | 0.287 | 0.222 | 33.006 | 4.008 | 0.000 | 2.413 | 0.289 | 0.153 | 75 | 74 | 0.189 | True |
| NA band+VWAP L/S 1.5R | NA | 418 | 0.395 | 0.025 | 0.020 | 8.252 | 0.733 | 0.232 | 1.136 | 0.005 | 0.034 | 205 | 213 | 0.017 | True |

## Daily R correlation

| index | #1 | #2 | #4 | #7 | G | NA |
|---|---|---|---|---|---|---|
| #1 | 1.000 | 0.086 | -0.054 | 0.029 | -0.018 | 0.099 |
| #2 | 0.086 | 1.000 | -0.047 | -0.028 | -0.002 | 0.435 |
| #4 | -0.054 | -0.047 | 1.000 | -0.038 | 0.019 | -0.040 |
| #7 | 0.029 | -0.028 | -0.038 | 1.000 | 0.044 | -0.005 |
| G | -0.018 | -0.002 | 0.019 | 0.044 | 1.000 | 0.045 |
| NA | 0.099 | 0.435 | -0.040 | -0.005 | 0.045 | 1.000 |

## Books (fixed fractional per 1R)

| book | rules | risk_pct | trades | sharpe | total_pct | total_pct_1.5x | mdd_pct | worst_day_pct | in_sample_mdd95 |
|---|---|---|---|---|---|---|---|---|---|
| Book 1 | #4 + #2 + #7 + G | 0.250 | 555 | 2.205 | 17.615 | 15.435 | 2.277 | -0.514 | 3.030 |
| Book 2 | #1 + #4 + #2 + #7 + G | 0.350 | 820 | 2.612 | 39.598 | 35.093 | 3.991 | -1.054 | 4.990 |
| Book 3 | #1 + #4 + NA + #7 + G | 0.350 | 1035 | 2.319 | 33.456 | 28.923 | 5.252 | -1.200 | 6.320 |

## Prop simulation (rolling Monday starts)

| book | run | gated | starts | phase1_pass_% | phase2_pass_% | payout_% | breach_daily_% | breach_dd_% | breach_asset_% | open_% | days_to_payout_med | max_day_loss_$ | full_return_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Book 1 | Alpha Direct $2.5K, 0.25%, no cap | True | 47 | nan | nan | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 | 196.056 | 15.518 | 15.040 |
| Book 1 | Alpha Direct $2.5K, 0.25%, $14.50 cap | True | 47 | nan | nan | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 | 171.745 | 15.518 | 15.227 |
| Book 2 | FundingPips 2-Step eval, 0.50% | False | 47 | 100.000 | 100.000 | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 | 207.854 | 161.410 | 52.572 |
| Book 2 | FundingPips 2-Step funded, 0.35% | True | 47 | nan | nan | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.812 | 112.655 | 30.172 |

## Data audit

| symbol | window | ref | ref_is | bars | first | last | missing_weekdays | bad_bars | med_2025 | med_2026 |
|---|---|---|---|---|---|---|---|---|---|---|
| XAUUSD | #1 02:00-02:15 ET | 0.250 | modelled fixed | 706178 | 2025-01-01 | 2026-12-29 | 2 | 0 | 0.560 | 0.630 |
| EURUSD | #4 19:00-02:00 ET | 0.150 | modelled fixed | 741301 | 2025-01-01 | 2026-12-29 | 0 | 0 | 0.400 | 0.300 |
| USATECHIDXUSD | RTH 09:30-16:00 ET | 1.450 | 2024 real | 680420 | 2025-01-01 | 2026-12-29 | 2 | 0 | 1.405 | 1.036 |
| USDJPY | Gotobi fix 00:55 UTC | 0.600 | 2024 real | 740960 | 2025-01-01 | 2026-12-29 | 0 | 0 | 0.500 | 0.400 |
| USDJPY | #7 03:00-06:00 ET | 0.500 | 2024 real | 740960 | 2025-01-01 | 2026-12-29 | 0 | 0 | 0.500 | 0.400 |

