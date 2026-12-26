"""Track 3: USDJPY Gotobi screens, 2020-2024 (2025-2026 refused). Rules only. Read-only.

    PYTHONPATH=python:research python research/usdjpy_gotobi_screen.py [--data ...] [--controls 500]

Reads research/data/usdjpy_m1_2020..2024.parquet (full BID+ASK; bid-only and 2025+ refused). Real Dukascopy bid/ask
plus $5/lot commission (100,000 USD a lot: 5e-5 x price in JPY per USD, about 0.7 pip); stress 1.5x the spread.

Calendar: Tokyo business days = Mon-Fri minus Japanese public holidays (static Cabinet Office table JP_HOLIDAYS,
2020-2026, substitute and citizens' holidays included; tests cross-check it) and the bank holidays Dec 31,
Jan 2, Jan 3. Gotobi days = the 5th, 10th, 15th, 20th, 25th, 30th and the last calendar day of each month, each
rolled back to the preceding Tokyo business day (duplicates merged).

  gotobi_postfix_short   sell 00:55 UTC (09:55 JST) on a Gotobi day, buy back 01:20 UTC; time exit only, or a
                         20-pip stop. 1R = 20 pips in both.
  gotobi_prefix_long_9h  buy 15:55 UTC the previous calendar day, sell 00:55 UTC (the fix); 60-pip stop, 200-pip
                         target; 1R = 60 pips. Ex-swap. It crosses the 17:00 New York rollover every time (wider
                         rollover spreads are in the data; swap is not). Monday Gotobi days are skipped (no Sunday
                         15:55 market).
  placebo                the postfix short on ordinary (non-Gotobi) Tokyo business days: is the flow Gotobi-specific?
Plus the random-direction control on every row, Benjamini-Hochberg q over the three strategy rows, the 00:55 UTC
spread profile and the cost share of a 20-pip stop.
"""
import argparse
import calendar
import dataclasses
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import screen_kit as sk
from backtest import DATA
from msle.config import load_risk
from walk_forward import OUT

YEARS = range(2020, 2025)
PIP = 0.01
COMM = 5.0 / 100_000                     # USD per USD of notional; x price = JPY per unit

_H = """
2020-01-01 2020-01-13 2020-02-11 2020-02-24 2020-03-20 2020-04-29 2020-05-04 2020-05-05 2020-05-06 2020-07-23
2020-07-24 2020-08-10 2020-09-21 2020-09-22 2020-11-03 2020-11-23
2021-01-01 2021-01-11 2021-02-11 2021-02-23 2021-04-29 2021-05-03 2021-05-04 2021-05-05 2021-07-22 2021-07-23
2021-08-09 2021-09-20 2021-09-23 2021-11-03 2021-11-23
2022-01-10 2022-02-11 2022-02-23 2022-03-21 2022-04-29 2022-05-03 2022-05-04 2022-05-05 2022-07-18 2022-08-11
2022-09-19 2022-09-23 2022-10-10 2022-11-03 2022-11-23
2023-01-02 2023-01-09 2023-02-23 2023-03-21 2023-05-03 2023-05-04 2023-05-05 2023-07-17 2023-08-11 2023-09-18
2023-10-09 2023-11-03 2023-11-23
2024-01-01 2024-01-08 2024-02-12 2024-02-23 2024-03-20 2024-04-29 2024-05-03 2024-05-06 2024-07-15 2024-08-12
2024-09-16 2024-09-23 2024-10-14 2024-11-04
2025-01-01 2025-01-13 2025-02-11 2025-02-24 2025-03-20 2025-04-29 2025-05-05 2025-05-06 2025-07-21 2025-08-11
2025-09-15 2025-09-23 2025-10-13 2025-11-03 2025-11-24
2026-01-01 2026-01-12 2026-02-11 2026-02-23 2026-03-20 2026-04-29 2026-05-04 2026-05-05 2026-05-06 2026-07-20
2026-08-11 2026-09-21 2026-09-22 2026-09-23 2026-10-12 2026-11-03 2026-11-23
"""
# Weekday public holidays only (a holiday on a weekend is listed through its substitute day, if any).
JP_HOLIDAYS = frozenset(date.fromisoformat(s) for s in _H.split())
BANK = frozenset(date(y, m, d) for y in range(2020, 2027) for m, d in ((1, 2), (1, 3), (12, 31)))


def tokyo_business(d: date) -> bool:
    return d.weekday() < 5 and d not in JP_HOLIDAYS and d not in BANK


def gotobi_dates(y0: int, y1: int) -> list[date]:
    out = set()
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            for day in {5, 10, 15, 20, 25, 30, last} - {x for x in (30,) if x > last}:
                d = date(y, m, day)
                while not tokyo_business(d):
                    d -= timedelta(days=1)
                out.add(d)
    return sorted(out)


def utc_ts(days, hh, mm) -> np.ndarray:
    return np.array([int(datetime(d.year, d.month, d.day, hh, mm, tzinfo=UTC).timestamp()) for d in days],
                    dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    ap.add_argument("--controls", type=int, default=500)
    args = ap.parse_args()
    paths = args.data or [DATA / f"usdjpy_m1_{y}.parquet" for y in YEARS]
    if missing := [p.name for p in paths if not p.exists()]:
        raise SystemExit(f"missing {', '.join(missing)}: run research/dukascopy_ingest.py --symbol USDJPY --from "
                         "2020-01-01 --to 2024-12-31 (full BID+ASK)")
    a = sk.load_bid_ask(paths)
    first, last = (datetime.fromtimestamp(int(x), UTC).date() for x in (a["ts"][0], a["ts"][-1]))
    goto = [d for d in gotobi_dates(first.year, last.year) if first <= d <= last]
    gset = set(goto)
    biz = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    plain = [d for d in biz if tokyo_business(d) and d not in gset]
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    rng = np.random.default_rng(7)
    gross, wide = sk.mid_only(a), sk.widen(a, 1.5)

    j = np.searchsorted(a["ts"], utc_ts(goto, 0, 55))
    j = j[(j < len(a["ts"]))]
    sp = (a["ask_o"][j] - a["bid_o"][j]) / PIP
    comm_pip = COMM * np.median(a["bid_o"][j]) / PIP
    print(f"{len(a['ts']):,} M1 bars {first}..{last}; {len(goto)} Gotobi days, {len(plain)} ordinary Tokyo business days")
    print(f"00:55 UTC spread on Gotobi days: median {np.median(sp):.2f} pip, p90 {np.percentile(sp, 90):.2f} pip; "
          f"commission {comm_pip:.2f} pip; all-in {np.median(sp) + comm_pip:.2f} pip = "
          f"{(np.median(sp) + comm_pip) / 20:.1%} of a 20-pip stop")

    def short_fix(days, stop):
        t = utc_ts(days, 0, 55)
        ref = a["bid_o"][np.minimum(np.searchsorted(a["ts"], t), len(a["ts"]) - 1)]
        return sk.trades(t, -1, ref + stop * PIP if stop else np.nan, deadline=utc_ts(days, 1, 20), r_unit=20 * PIP)

    pre = [d for d in goto if d.weekday() != 0]
    t_pre = utc_ts([d - timedelta(days=1) for d in pre], 15, 55)
    ref = a["ask_o"][np.minimum(np.searchsorted(a["ts"], t_pre), len(a["ts"]) - 1)]
    rows = [("gotobi_postfix_short, time exit", short_fix(goto, 0), True),
            ("gotobi_postfix_short, 20-pip stop", short_fix(goto, 20), True),
            ("gotobi_prefix_long_9h, 60/200 pip (ex-swap)",
             sk.trades(t_pre, 1, ref - 60 * PIP, ref + 200 * PIP, utc_ts(pre, 0, 55), r_unit=60 * PIP), True),
            ("placebo: same short on ordinary days, time exit", short_fix(plain, 0), False),
            ("placebo: same short on ordinary days, 20-pip stop", short_fix(plain, 20), False)]
    out = []
    for name, tr, family in rows:
        comm = COMM * a["bid_o"][np.minimum(np.searchsorted(a["ts"], tr["t"]), len(a["ts"]) - 1)]
        res = sk.run(tr, a, comm)
        sk.export_res(sk.slug("usdjpy_gotobi", name), name, "USDJPY", "usdjpy_gotobi_screen", tr, a, comm)
        cm = comm[res["ok"]]
        row = {"row": name, "family": family, **sk.metrics(res, L, YEARS)}
        if row["trades"] >= 3:
            row["gross_R"] = sk.run(tr, gross)["r"].mean()
            row["net_R 1.5x"] = sk.run(tr, wide, comm * 1.5)["r"].mean()
            row["ctrl_R"], row["p_ctrl"] = sk.random_direction(res, tr, a, cm, rng, args.controls)
            row["net_pips"] = (res["r"] * res["R"]).mean() / PIP
        out.append(row)
        print(f"  {name:52s} n {row['trades']:4d}  net {row.get('net_R', np.nan):+.3f}R  t {row.get('t', np.nan):+.2f}",
              flush=True)
    df = pd.DataFrame(out)
    fam = df["family"] & df["p"].notna()
    df.loc[fam, "q_BH"] = sk.bh_q(df.loc[fam, "p"])
    pd.set_option("display.width", 300, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    cols = ["row", "trades", "win", "gross_R", "net_R", "net_pips", "t", "p", "q_BH", "pf", "mdd_pct", "pos_yrs",
            "net_R 1.5x", "total_pct", "excl_top10_pct", "ctrl_R", "p_ctrl", "tgt_hit", "stop_hit"]
    print("\n== Track 3, 2020-2024 (q_BH over the 3 strategy rows; placebo rows are controls) ==")
    print(df[[c for c in cols if c in df]].to_string(index=False))
    print(df[["row", *[f"ev_{y}" for y in YEARS]]].to_string(index=False))
    print(f"USDJPY buy-and-hold {first}..{last}: {(a['bid_o'][-1] / a['bid_o'][0] - 1) * 100:+.1f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "usdjpy_gotobi_screen.csv", index=False)


if __name__ == "__main__":
    main()
