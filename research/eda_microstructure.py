"""Read-only intraday microstructure EDA, 2020-2024 (2025-2026 stay sealed). No rules, no fitting.

    python research/eda_microstructure.py --symbol XAUUSD      # research/data/xauusd_m1_2020..2024.parquet
    python research/eda_microstructure.py --symbol EURUSD      # research/data/eurusd_m1_2020..2024.parquet

Costs (round trip, price units): XAUUSD 0.25 spread + $7/lot (0.07/oz); EURUSD 0.15 pip spread + $5/lot
(0.5 pip) = 0.65 pip, about 0.6 bps (FundingPips-style); other symbols need --cost.
Event windows, on 15m bars in London local time: XAUUSD the LBMA fixes (10:30, 15:00); EURUSD the
London open (08:00) and the WM/Reuters 16:00 fix (its 15:45-16:00 bar). UTC hour 7 is in the hour table.
Prices are Dukascopy M1 bid (the history is bid-only; a constant spread does not change returns).
Returns are close-to-close log returns in basis points between contiguous bars only, so the daily
close and weekend gaps are reported separately, not hidden in an hour.

  1. UTC hour profile: mean bps (pooled and per year), t, median 1h range, positive years of 5, and each
     hour's share of the whole 2020-2024 move; then the symbol's event windows (London local time).
  2. Continuation vs mean reversion by session (UTC): Asia 00-07, London 07-12, NY overlap 12-16,
     NY late 16-21. Lag-1 autocorrelation of 15m and 1h returns within a session, and the next 1 and 4
     bars after a bar whose body exceeds 1.5x ATR(14) (signed: + = continuation), up and down bars apart.
  3. Range breaks: the first M1 close above/below the Asian range (00:00-07:00 UTC, breaks 07:00-21:00
     UTC) and the prior trading day's high/low (17:00 New York days). Signed return +1h/+2h/+4h after the
     break (+ = follow-through), gross, net of trading the break, and net of fading it (cost / price).
"""
import argparse
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl

from backtest import DATA, load_m1
from msle.features import atr, trading_day_ids

YEARS = range(2020, 2025)
COSTS = {"XAUUSD": 0.25 + 7.0 / 100,        # spread + round-trip commission ($7/lot, 100 oz)
         "EURUSD": 0.15e-4 + 5.0 / 100_000}  # 0.15 pip + $5/lot on 100,000 EUR (0.5 pip)
EVENTS = {"XAUUSD": (("AM fix 10:30", 10 * 60 + 30), ("PM fix 15:00", 15 * 60)),
          "EURUSD": (("London open 08:00", 8 * 60), ("WM/Reuters fix 16:00", 16 * 60))}
LONDON = ZoneInfo("Europe/London")
SESSIONS = (("Asia 00-07", 0, 7), ("London 07-12", 7, 12), ("NY overlap 12-16", 12, 16), ("NY late 16-21", 16, 21))


def tstat(x) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else np.nan


def pos_years(x, yr) -> int:
    return int(sum(np.nanmean(x[yr == y]) > 0 for y in YEARS if np.isfinite(x[yr == y]).any()))


def bars(m1: pl.DataFrame, minutes: int) -> dict:
    df = (m1.group_by_dynamic("ts", every=f"{minutes}m", closed="left", label="left")
          .agg(o=pl.col("bid_o").first(), h=pl.col("bid_h").max(), l=pl.col("bid_l").min(), c=pl.col("bid_c").last()))
    b = {k: df[k].to_numpy().astype(np.float64) for k in "ohlc"}
    b["ts"] = df["ts"].dt.epoch("s").to_numpy().astype(np.int64)
    b["r"] = np.r_[np.nan, np.log(b["c"][1:] / b["c"][:-1]) * 1e4]
    b["r"][np.r_[True, np.diff(b["ts"]) != minutes * 60]] = np.nan          # contiguous bars only
    b["yr"] = b["ts"].astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
    b["hour"] = (b["ts"] % 86400) // 3600
    return b


def session_of(hour) -> np.ndarray:
    out = np.full(len(hour), "", dtype=object)
    for name, a, z in SESSIONS:
        out[(hour >= a) & (hour < z)] = name
    return out


def hour_profile(b1h, total_bps):
    rows = []
    rng = (b1h["h"] - b1h["l"]) / b1h["c"] * 1e4
    for h in range(24):
        m = b1h["hour"] == h
        r = b1h["r"][m]
        rows.append({"utc_hour": h, "n": int(np.isfinite(r).sum()), "mean_bps": np.nanmean(r), "t": tstat(r),
                     "median_range_bps": np.nanmedian(rng[m]), "pos_years": pos_years(r, b1h["yr"][m]),
                     "sum_bps": np.nansum(r), "share_of_move": np.nansum(r) / total_bps,
                     **{f"mean_{y}": np.nanmean(r[b1h["yr"][m] == y]) if np.isfinite(r[b1h["yr"][m] == y]).any()
                        else np.nan for y in YEARS}})
    return pd.DataFrame(rows)


def event_profile(b15, events):
    loc = [datetime.fromtimestamp(int(t), UTC).astimezone(LONDON) for t in b15["ts"]]
    slot = np.array([d.hour * 60 + d.minute for d in loc])
    rows = []
    for fix, mins in events:
        for off in (-30, -15, 0, 15):
            m = slot == mins + off
            r = b15["r"][m]
            rows.append({"event": fix, "15m bar (London)": f"{(mins + off) // 60:02d}:{(mins + off) % 60:02d}",
                         "n": int(np.isfinite(r).sum()), "mean_bps": np.nanmean(r), "t": tstat(r),
                         "pos_years": pos_years(r, b15["yr"][m])})
    return pd.DataFrame(rows)


def reversion(b, tf):
    r, ses = b["r"], session_of(b["hour"])
    prev = np.r_[np.nan, r[:-1]]
    same = np.r_[False, ses[1:] == ses[:-1]]
    a = np.r_[np.nan, atr(b["h"], b["l"], b["c"], 14)[:-1]]              # ATR known before the bar
    body = b["c"] - b["o"]
    big = np.abs(body) > 1.5 * a
    nxt = np.r_[r[1:], np.nan]
    c4 = np.r_[np.log(b["c"][4:] / b["c"][:-4]) * 1e4, np.full(4, np.nan)]
    c4[np.r_[b["ts"][4:] - b["ts"][:-4] != 4 * tf * 60, np.full(4, True)]] = np.nan
    ac_rows, big_rows = [], []
    for name, _, _ in SESSIONS:
        m = (ses == name) & same & np.isfinite(r) & np.isfinite(prev)
        per = {f"ac_{y}": np.corrcoef(r[m & (b["yr"] == y)], prev[m & (b["yr"] == y)])[0, 1] for y in YEARS}
        ac = np.corrcoef(r[m], prev[m])[0, 1]
        ac_rows.append({"tf": f"{tf}m", "session": name, "pairs": int(m.sum()), "lag1_ac": ac,
                        "t": ac * np.sqrt(m.sum()), **per})
        for d, lab in ((1, "up bar"), (-1, "down bar")):
            mb = (ses == name) & big & (np.sign(body) == d)
            s1, s4 = d * nxt[mb], d * c4[mb]
            big_rows.append({"tf": f"{tf}m", "session": name, "big bar": lab, "n": int(np.isfinite(s1).sum()),
                             "next_bps": np.nanmean(s1), "t_next": tstat(s1), "hit_next": np.nanmean(s1 > 0),
                             "next4_bps": np.nanmean(s4), "t_next4": tstat(s4), "pos_years_next4": pos_years(s4, b["yr"][mb])})
    return pd.DataFrame(ac_rows), pd.DataFrame(big_rows)


def breaks(m1: pl.DataFrame, cost: float):
    ts = m1["ts"].dt.epoch("s").to_numpy().astype(np.int64)
    h, l, c = (m1[f"bid_{x}"].to_numpy().astype(np.float64) for x in "hlc")
    date, mins = ts // 86400, (ts % 86400) // 60
    tday = trading_day_ids(ts)
    events = []                                                            # (level, direction, index)
    for d in np.unique(date):
        i0, i1 = np.searchsorted(date, d), np.searchsorted(date, d + 1)
        asia, after = np.arange(i0, i1)[mins[i0:i1] < 420], np.arange(i0, i1)[(mins[i0:i1] >= 420) & (mins[i0:i1] < 1260)]
        if len(asia) < 300 or not len(after):
            continue
        hi, lo = h[asia].max(), l[asia].min()
        for lev, sgn, hit in (("Asian range", 1, c[after] > hi), ("Asian range", -1, c[after] < lo)):
            if hit.any():
                events.append((lev, sgn, after[np.argmax(hit)]))
    days, start = np.unique(tday, return_index=True)
    ends = np.r_[start[1:], len(ts)]
    for k in range(1, len(days)):
        ph, pl_ = h[start[k - 1]:ends[k - 1]].max(), l[start[k - 1]:ends[k - 1]].min()
        idx = np.arange(start[k], ends[k])
        for sgn, hit in ((1, c[idx] > ph), (-1, c[idx] < pl_)):
            if hit.any():
                events.append(("prior-day H/L", sgn, idx[np.argmax(hit)]))
    rows = []
    for lev, sgn, i in events:
        row = {"level": lev, "break": "upside" if sgn > 0 else "downside", "year": int(str(np.datetime64(int(ts[i]), "s"))[:4]),
               "session": next((n for n, a, z in SESSIONS if a <= (ts[i] % 86400) // 3600 < z), "rollover/other"),
               "cost_bps": cost / c[i] * 1e4}
        for hz in (1, 2, 4):
            j = np.searchsorted(ts, ts[i] + hz * 3600)
            ok = j < len(ts) and ts[j] - (ts[i] + hz * 3600) <= 300           # no market-closed gap in between
            row[f"follow_{hz}h"] = sgn * np.log(c[j] / c[i]) * 1e4 if ok else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def break_table(ev: pd.DataFrame, by):
    rows = []
    for key, g in ev.groupby(by, sort=False):
        for hz in (1, 2, 4):
            f = g[f"follow_{hz}h"].to_numpy()
            yr = g["year"].to_numpy()
            rows.append({**dict(zip(by, key)), "horizon": f"+{hz}h", "n": int(np.isfinite(f).sum()),
                         "gross_follow_bps": np.nanmean(f), "t": tstat(f), "hit": np.nanmean(f[np.isfinite(f)] > 0),
                         "pos_years": pos_years(f, yr), "net_follow_bps": np.nanmean(f - g["cost_bps"]),
                         "net_fade_bps": np.nanmean(-f - g["cost_bps"])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--cost", type=float, help="round-trip cost in price units (default: COSTS[symbol])")
    args = ap.parse_args()
    sym = args.symbol.upper()
    cost = args.cost if args.cost is not None else COSTS.get(sym)
    if cost is None:
        raise SystemExit(f"no default cost for {sym}: pass --cost (round trip, price units)")
    paths = [DATA / f"{sym.lower()}_m1_{y}.parquet" for y in YEARS]
    if missing := [p.name for p in paths if not p.exists()]:
        raise SystemExit(f"missing {missing}: run research/dukascopy_ingest.py --symbol {sym} --bid-only "
                         "--from 2020-01-01 --to 2024-12-31 first")
    m1 = load_m1(paths)
    assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC), "2025+ must stay sealed"
    days = m1.group_by(pl.col("ts").dt.year().alias("y")).agg(pl.col("ts").dt.date().n_unique().alias("d"))
    if short := {y: d for y, d in zip(days["y"], days["d"]) if d < 240}:
        raise SystemExit(f"incomplete years {short} (< 240 trading days): finish the download first")
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200,
                  "display.float_format", "{:.3f}".format)
    c = m1["bid_c"].to_numpy()
    total = np.log(c[-1] / c[0]) * 1e4
    b1h, b15 = bars(m1, 60), bars(m1, 15)
    print(f"{sym}: {m1.height:,} M1 bid bars {m1['ts'].min():%Y-%m-%d}..{m1['ts'].max():%Y-%m-%d}: {c[0]:.6g} -> {c[-1]:.6g} "
          f"({total:+.0f} bps log). Typical cost per trade {cost / np.median(c) * 1e4:.2f} bps.")

    hp = hour_profile(b1h, total)
    print("\n1. UTC HOUR PROFILE (1h close-to-close, contiguous bars)")
    print(hp.to_string(index=False))
    gaps = total - np.nansum(b1h["r"])
    print(f"   sum of hourly returns {np.nansum(b1h['r']):+.0f} bps; gaps (daily close + weekends) {gaps:+.0f} bps")
    gap_r = np.r_[np.nan, np.log(b1h["c"][1:] / b1h["c"][:-1]) * 1e4]
    dt = np.r_[3600, np.diff(b1h["ts"])]
    for lab, m in (("daily break (2-3h)", (dt > 3600) & (dt <= 3 * 3600)), ("weekend (> 24h)", dt > 86400),
                   ("other missing hours", (dt > 3 * 3600) & (dt <= 86400))):
        g = gap_r[m]
        print(f"     {lab:20s} n {m.sum():5d}  sum {np.nansum(g):+6.0f} bps  mean {np.nanmean(g):+.2f}  t {tstat(g):+.2f}"
              f"  positive years {pos_years(g, b1h['yr'][m])}")
    for name, a, z in SESSIONS:
        print(f"   {name:17s} sum {hp[(hp.utc_hour >= a) & (hp.utc_hour < z)].sum_bps.sum():+7.0f} bps")
    rest = hp[(hp.utc_hour >= 21)].sum_bps.sum()
    print(f"   {'21-24 UTC':17s} sum {rest:+7.0f} bps")
    if EVENTS.get(sym):
        print("\n   event windows (15m bars, London local time)")
        print(event_profile(b15, EVENTS[sym]).to_string(index=False))

    print("\n2. CONTINUATION vs MEAN REVERSION BY SESSION (UTC hours)")
    for b, tf in ((b15, 15), (b1h, 60)):
        ac, big = reversion(b, tf)
        print(ac.to_string(index=False))
        print(big.to_string(index=False))

    ev = breaks(m1, cost)
    print("\n3. RANGE BREAKS (first M1 close beyond the level; + = follow-through; net = minus cost)")
    print(break_table(ev, ["level", "break"]).to_string(index=False))
    print("\n   by session of the break")
    print(break_table(ev, ["level", "break", "session"]).query("horizon == '+2h'").to_string(index=False))


if __name__ == "__main__":
    main()
