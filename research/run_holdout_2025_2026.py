"""One-shot 2025-01-01 .. 2026-12-29 holdout of the frozen rules and books (docs/holdout_freeze_2025_2026.md).

    PYTHONPATH=python:research python research/run_holdout_2025_2026.py --audit-only                 # data quality only
    PYTHONPATH=python:research python research/run_holdout_2025_2026.py --dry-run                    # 2023-2024 rehearsal
    PYTHONPATH=python:research python research/run_holdout_2025_2026.py --confirm-one-shot-holdout   # the one shot

The holdout run refuses unless --confirm-one-shot-holdout is given; unless the freeze manifest and this script are
committed and unmodified; unless every frozen rule file is byte-identical to the manifest's freeze_commit; unless
research/out/holdout_2025_2026_report.md does not exist yet (one shot); and unless the data audit passes.

Rules run through the frozen research code itself: five_market_atr_screen builders (#1 #2 #4 #7), the Gotobi
20-pip short exactly as usdjpy_gotobi_screen builds it, and Noise-Area band+VWAP L/S with the 1.5R hard stop of
nas100_noise_area_stop. Only the data window differs: M1 bars from the warm-up date (signal inputs only) to the
window's last day, trades on window days only. The screens' own loaders and exporter refuse 2025+ by design
(the dashboard and the screens stay sealed); this script loads its window itself, writes its trade files to
research/out/trades_holdout/, and lifts prop_sim's seal only inside its own process.
--dry-run runs the same code on 2023-2024 (warm-up from 2022-11-01) and checks every trade against the
research exports; it is the rehearsal that the holdout path is the in-sample path.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import five_market_atr_screen as fm
import nas100_noise_area as na
import nas100_noise_area_stop as nst
import prop_sim as ps
import screen_kit as sk
import usdjpy_gotobi_screen as ug
from backtest import DATA, load_m1
from msle.features import trading_day_ids
from msle.strategies.gotobi import gotobi_dates
from msle.strategies.noise_area import Params, levels, positions
from msle.strategies.noise_area import trades as na_trades

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "holdout_freeze_2025_2026.md"
OUT = ROOT / "research" / "out"
FROZEN = ["research/five_market_atr_screen.py", "research/usdjpy_gotobi_screen.py", "research/nas100_noise_area.py",
          "research/nas100_noise_area_stop.py", "research/screen_kit.py", "research/prop_sim.py", "research/backtest.py",
          "research/monte_carlo.py", "python/msle/strategies/", "python/msle/features.py", "config/research.json"]
SYMS = ("XAUUSD", "EURUSD", "USATECHIDXUSD", "USDJPY")
NAS = "USATECHIDXUSD"
EXTRA_CLOSED = {date(2025, 1, 9)}          # NYSE closed (national day of mourning); #2 and NA only (pre-registered)
CAT_K = 1.5


@dataclass(frozen=True)
class Window:
    name: str
    start: date
    end: date
    warm: date
    holdout: bool


HOLDOUT = Window("holdout_2025_2026", date(2025, 1, 1), date(2026, 12, 29), date(2024, 11, 1), True)
DRY = Window("holdout_dryrun_2023_2024", date(2023, 1, 1), date(2024, 12, 31), date(2022, 11, 1), False)

# id: (label, symbol, research export key for the dry-run parity check)
RULES = {"#1": ("#1 XAU Mom", "XAUUSD", "five_market__xauusd__1_xau_ny_mom"),
         "#2": ("#2 NAS100", NAS, "five_market__usatechidxusd__2_nas100_open_mom"),
         "#4": ("#4 EUR Fade", "EURUSD", "five_market__eurusd__4_eurusd_fade_short"),
         "#7": ("#7 JPY Trend", "USDJPY", "five_market__usdjpy__7_usdjpy_lon_trend_mom"),
         "G": ("Gotobi postfix short 20-pip", "USDJPY", "usdjpy_gotobi__gotobi_postfix_short_20_pip_stop"),
         "NA": ("NA band+VWAP L/S 1.5R", NAS, "nas100_noise_area__band_vwap_l_s")}
BOOKS = {"Book 1": {"rules": ["#4", "#2", "#7", "G"], "risk": 0.25, "mdd95": 3.03},
         "Book 2": {"rules": ["#1", "#4", "#2", "#7", "G"], "risk": 0.35, "mdd95": 4.99},
         "Book 3": {"rules": ["#1", "#4", "NA", "#7", "G"], "risk": 0.35, "mdd95": 6.32}}
PROP = {"Book 1": [("Alpha Direct $2.5K, 0.25%, no cap", "Alpha Direct $2.5K", {"risk_pct": 0.25}, True),
                   ("Alpha Direct $2.5K, 0.25%, $14.50 cap", "Alpha Direct $2.5K",
                    {"risk_pct": 0.25, "daily_profit_cap_usd": 14.5}, True)],
        "Book 2": [("FundingPips 2-Step eval, 0.50%", "FundingPips 2-Step Std", {"risk_pct": 0.50}, False),
                   ("FundingPips 2-Step funded, 0.35%", "FundingPips 2-Step Std", {"risk_pct": 0.35, "eval_phases": 0},
                    True)]}
MIN_JUDGED = 10


# ---- freeze ----------------------------------------------------------------------------------------------------
def git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def freeze_commit(text: str) -> str:
    m = re.search(r"^freeze_commit: ([0-9a-f]{40})$", text, re.M)
    if not m:
        raise SystemExit("freeze manifest has no 'freeze_commit: <40-hex>' line")
    return m.group(1)


def frozen_changes(commit: str) -> list[str]:
    """Frozen files that differ from `commit` in the working tree, or are new and untracked there."""
    if git("cat-file", "-e", f"{commit}^{{commit}}").returncode:
        raise SystemExit(f"freeze_commit {commit} is not in this repository")
    changed = git("diff", "--name-only", commit, "--", *FROZEN).stdout.split()
    new = [ln[3:] for ln in git("status", "--porcelain", "--untracked-files=all", "--", *FROZEN).stdout.splitlines()
           if ln.startswith("??")]
    return sorted(set(changed) | set(new))


def clean_in_git(path: Path) -> bool:
    rel = str(path.relative_to(ROOT))
    return not git("ls-files", "--error-unmatch", rel).returncode and not git("status", "--porcelain", "--", rel).stdout.strip()


def freeze_check() -> dict:
    for p in (MANIFEST, Path(__file__).resolve()):
        if not p.exists() or not clean_in_git(p):
            raise SystemExit(f"{p.relative_to(ROOT)} must be committed and unmodified before the holdout")
    text = MANIFEST.read_text()
    commit = freeze_commit(text)
    if bad := frozen_changes(commit):
        raise SystemExit(f"frozen files differ from freeze_commit {commit[:7]}: {bad}")
    return {"freeze_commit": commit, "manifest_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "runner_commit": git("log", "-1", "--format=%H", "--", str(Path(__file__).resolve().relative_to(ROOT))).stdout.strip(),
            "head": git("rev-parse", "HEAD").stdout.strip()}


# ---- data ------------------------------------------------------------------------------------------------------
def year_paths(sym, w, data_dir=DATA) -> list[Path]:
    return [Path(data_dir) / f"{sym.lower()}_m1_{y}.parquet" for y in range(w.warm.year, w.end.year + 1)]


def utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def load(sym, w, data_dir=DATA) -> pl.DataFrame:
    """M1 bars from the warm-up date through the window's last day. Bid-only bars (the 2024 XAUUSD / EURUSD
    warm-up) get the in-sample fixed spread; in the holdout a bid-only bar on a window day is refused."""
    paths = year_paths(sym, w, data_dir)
    if missing := [p.name for p in paths if not p.exists()]:
        raise SystemExit(f"{sym}: missing {missing}")
    m1 = load_m1(paths).filter((pl.col("ts") >= utc(w.warm)) & (pl.col("ts") < utc(w.end + timedelta(days=1))))
    null = m1["ask_c"].is_null()
    if null.any():
        if sym not in fm.FIXED_SPREAD:
            raise SystemExit(f"{sym}: {null.sum():,} bid-only bars (needs the full BID+ASK download)")
        if w.holdout and (null & (m1["ts"] >= utc(w.start))).any():
            raise SystemExit(f"{sym}: bid-only bars inside the holdout window: re-download with BID+ASK")
        m1 = m1.with_columns(*[pl.when(pl.col(f"ask_{x}").is_null()).then(pl.col(f"bid_{x}") + fm.FIXED_SPREAD[sym])
                               .otherwise(pl.col(f"ask_{x}")).alias(f"ask_{x}") for x in "ohlc"])
    return m1


def arrays(m1: pl.DataFrame) -> dict:
    a = {"ts": m1["ts"].dt.epoch("s").to_numpy().astype(np.int64), "volume": m1["volume"].to_numpy()}
    for s in ("bid", "ask"):
        for x in "ohlc":
            a[f"{s}_{x}"] = m1[f"{s}_{x}"].to_numpy().astype(np.float64)
    return a


# entry-window spread checks: (label, minute filter on (ET minute, UTC minute)); in-sample reference spread
SPREAD_WINDOWS = {"XAUUSD": [("#1 02:00-02:15 ET", lambda et, u: (et >= 120) & (et < 135))],
                  "EURUSD": [("#4 19:00-02:00 ET", lambda et, u: (et >= 1140) | (et < 120))],
                  NAS: [("RTH 09:30-16:00 ET", lambda et, u: (et >= 570) & (et < 960))],
                  "USDJPY": [("Gotobi fix 00:55 UTC", lambda et, u: u == 55),
                             ("#7 03:00-06:00 ET", lambda et, u: (et >= 180) & (et < 360))]}


def spread_med(a, keep) -> float:
    sp = a["ask_o"] - a["bid_o"]
    return float(np.median(sp[keep])) if keep.any() else np.nan


def ref_spread(sym, year, f, data_dir=DATA) -> float:
    b = arrays(load_m1([Path(data_dir) / f"{sym.lower()}_m1_{year}.parquet"]))
    return spread_med(b, f(sk.et_minute(b["ts"]), (b["ts"] % 86400) // 60))


def audit(w, data_dir=DATA) -> tuple[bool, list[dict], list[str]]:
    """Data quality over the window (never returns): files, BID+ASK, coverage, missing weekdays, bad bars, and the
    median spread in each rule's entry window per year vs its in-sample reference."""
    rows, problems = [], []
    for sym in SYMS:
        try:
            a = arrays(load(sym, w, data_dir))
        except SystemExit as e:
            problems.append(str(e))
            continue
        unit = fm.UNIT[sym][0]
        t0 = int(utc(w.start).timestamp())
        win = a["ts"] >= t0
        d = pd.to_datetime(a["ts"][win], unit="s", utc=True).date
        have = set(d)
        if not have:
            problems.append(f"{sym}: no bars in the window")
            continue
        first, last = min(have), max(have)
        wk = [w.start + timedelta(days=i) for i in range((w.end - w.start).days + 1)]
        gaps = [x for x in wk if x.weekday() < 5 and x not in have and (x.month, x.day) not in ((12, 25), (1, 1))]
        bad = np.zeros(win.sum(), bool)
        for s in ("bid", "ask"):
            o, h, lo, c = (a[f"{s}_{x}"][win] for x in "ohlc")
            bad |= (h < lo) | (o > h) | (o < lo) | (c > h) | (c < lo) | ~np.isfinite(o + h + lo + c)
        bad |= (a["ask_c"][win] < a["bid_c"][win]) | (a["ask_o"][win] < a["bid_o"][win])
        if first > w.start + timedelta(days=3) or last < w.end:
            problems.append(f"{sym}: covers {first}..{last}, needs {w.start}..{w.end}")
        if len(gaps) > 5:
            problems.append(f"{sym}: {len(gaps)} weekdays without bars (first {gaps[:5]})")
        if bad.mean() > 0.001:
            problems.append(f"{sym}: {bad.mean():.2%} bad OHLC / negative-spread bars")
        et, um = sk.et_minute(a["ts"]), (a["ts"] % 86400) // 60
        yr = pd.to_datetime(a["ts"], unit="s", utc=True).year.to_numpy()
        for lab, f in SPREAD_WINDOWS[sym]:
            m = f(et, um)
            if sym in fm.FIXED_SPREAD:
                ref, ref_lab = fm.FIXED_SPREAD[sym], "modelled fixed"
            else:                                     # the whole in-sample year before the window
                ref, ref_lab = ref_spread(sym, w.start.year - 1, f, data_dir), f"{w.start.year - 1} real"
            row = {"symbol": sym, "window": lab, "ref": ref * unit, "ref_is": ref_lab, "bars": int(win.sum()),
                   "first": str(first), "last": str(last), "missing_weekdays": len(gaps), "bad_bars": int(bad.sum())}
            for y in range(w.start.year, w.end.year + 1):
                med = spread_med(a, m & win & (yr == y))
                row[f"med_{y}"] = med * unit
                if np.isfinite(ref) and not med <= 3 * ref:
                    problems.append(f"{sym} {lab} {y}: median spread {med * unit:.3g} > 3 x reference {ref * unit:.3g}")
            rows.append(row)
    return not problems, rows, problems


# ---- rules -----------------------------------------------------------------------------------------------------
def in_window(d: date, w, sym) -> bool:
    return w.start <= d <= w.end and not (sym == NAS and d in EXTRA_CLOSED)


def five_rule(rid, data, w) -> tuple[dict, dict]:
    """(trades at base cost, trades at 1.5x) of a five_market rule, through its frozen builder."""
    sym, name = fm.rule(rid.lstrip("#"))[0], fm.rule(rid.lstrip("#"))[1]
    a = data[sym]
    years, fm.YEARS = fm.YEARS, range(w.start.year, w.end.year + 1)     # the NYSE calendar years of days_atr
    try:
        days, atr = fm.days_atr(sym, a)
    finally:
        fm.YEARS = years
    keep = np.array([in_window(fm.morning(d), w, sym) for d in days], bool)
    days, atr = days[keep], atr[keep]
    build, comm = fm.builder(name, days, atr, data), fm.comm_fn(sym, a)
    tr, _ = fm.drop_closed(build(a), a, comm)
    base = resolved(tr, a, comm(tr))
    wide = sk.widen(a, 1.5)
    tr_w, _ = fm.drop_closed(build(wide), wide, lambda t: comm(t, 1.5))
    stress = sk.run(tr_w, wide, comm(tr_w, 1.5))
    return base, {k: stress[k] for k in ("t_in", "t_out", "r")}


def gotobi_rule(a, w) -> tuple[dict, dict]:
    goto = [d for d in gotobi_dates(w.start.year, w.end.year) if w.start <= d <= w.end]
    t = ug.utc_ts(goto, 0, 55)
    ix = lambda x: np.minimum(np.searchsorted(a["ts"], x), len(a["ts"]) - 1)           # noqa: E731
    ref = a["bid_o"][ix(t)]
    tr = sk.trades(t, -1, ref + 20 * ug.PIP, deadline=ug.utc_ts(goto, 1, 20), r_unit=20 * ug.PIP)
    comm = ug.COMM * a["bid_o"][ix(tr["t"])]
    stress = sk.run(tr, sk.widen(a, 1.5), comm * 1.5)
    return resolved(tr, a, comm), {k: stress[k] for k in ("t_in", "t_out", "r")}


def resolved(tr, a, comm) -> dict:
    """export_res's trade set: net on a, gross on mid, kept where both resolve."""
    res, g = sk.run(tr, a, comm), sk.run(tr, sk.mid_only(a))
    both = res["ok"] & g["ok"]
    pick = {k: v[both[res["ok"]]] for k, v in res.items() if k != "ok"}
    j = np.searchsorted(a["ts"], pick["t_in"])
    return {"t_in": pick["t_in"], "t_out": pick["t_out"], "side": pick["side"], "entry": pick["e"], "stop": pick["stop"],
            "exit": pick["x"], "r": pick["r"], "r_gross": g["r"][both[g["ok"]]],
            "cost_r": (a["ask_o"][j] - a["bid_o"][j]) / pick["R"] + pick["comm_r"], "R": pick["R"], "why": pick["why"]}


def widen_pl(m1: pl.DataFrame, k: float) -> pl.DataFrame:
    cols = []
    for x in "ohlc":
        mid, half = (pl.col(f"bid_{x}") + pl.col(f"ask_{x}")) / 2, (pl.col(f"ask_{x}") - pl.col(f"bid_{x}")) / 2
        cols += [(mid - k * half).alias(f"bid_{x}"), (mid + k * half).alias(f"ask_{x}")]
    return m1.with_columns(cols)


def na_rule(m1, w) -> tuple[dict, dict]:
    """Noise-Area band+VWAP L/S, 1R = 14-session daily std, 1.5R hard stop (nas100_noise_area_stop.stopped)."""
    ts, col, gm, gb, ga = na.grids(m1)
    p = Params(vwap_entry=True)
    lv = levels(gm, Params())
    tr = na_trades(positions(levels(gm, p), p))
    tr = tr[np.isfinite(lv["vol"][tr[:, 0]])]
    tr = tr[np.array([in_window(gm["date"][d], w, NAS) for d in tr[:, 0]], bool)]
    f = na.trade_frame(gm, gb, ga, lv, tr)
    r, hit = nst.stopped(f, ts, col, CAT_K)
    px_g, _ = na.pnl(f, "gross")
    px_r, _ = na.pnl(f, "real")
    tsw, colw, gmw, gbw, gaw = na.grids(widen_pl(m1, 1.5))
    fw = na.trade_frame(gmw, gbw, gaw, lv, tr)
    r_w, _ = nst.stopped(fw, tsw, colw, CAT_K)
    base = {"t_in": f["t_in"], "t_out": f["t_out"], "side": f["s"], "entry": np.where(f["s"] > 0, f["ai"], f["bi"]),
            "stop": np.full(len(r), np.nan), "exit": np.where(f["s"] > 0, f["bo"], f["ao"]), "r": r,
            "r_gross": px_g / f["R"], "cost_r": (px_g - px_r) / f["R"], "R": f["R"], "why": hit.astype(int)}
    return base, {"t_in": fw["t_in"], "t_out": fw["t_out"], "r": r_w}


def run_rules(w, data_dir=DATA) -> tuple[dict, dict, dict]:
    m1 = {s: load(s, w, data_dir) for s in SYMS}
    data = {s: arrays(m) for s, m in m1.items()}
    base, stress = {}, {}
    for rid in ("#1", "#2", "#4", "#7"):
        base[rid], stress[rid] = five_rule(rid, data, w)
    base["G"], stress["G"] = gotobi_rule(data["USDJPY"], w)
    base["NA"], stress["NA"] = na_rule(m1[NAS], w)
    return base, stress, data


def export(base, out: Path, w) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for rid, t in base.items():
        key = sk.slug(w.name, rid.lstrip("#"))
        pd.DataFrame(t).to_csv(out / f"{key}.csv", index=False)
        (out / f"{key}.json").write_text(json.dumps({"key": key, "label": RULES[rid][0], "symbol": RULES[rid][1],
                                                     "source": "run_holdout_2025_2026", "trades": len(t["r"])}, indent=1))


def key_of(rid, w) -> str:
    return sk.slug(w.name, rid.lstrip("#"))


# ---- evaluation ------------------------------------------------------------------------------------------------
def rule_stats(base, stress, w) -> pd.DataFrame:
    years = range(w.start.year, w.end.year + 1)
    rows = []
    for rid, t in base.items():
        s = sk.summary(t["r"], t["r_gross"], t["cost_r"], t["t_in"], years)
        s.pop("net_R_1.5x", None)
        r15 = stress[rid]["r"]
        rows.append({"rule": RULES[rid][0], "id": rid, **s, "net_R_1.5x": float(np.mean(r15)) if len(r15) else np.nan,
                     "judged": len(t["r"]) >= MIN_JUDGED})
    return pd.DataFrame(rows)


def daily_corr(base) -> pd.DataFrame:
    s = {rid: pd.Series(t["r"], index=trading_day_ids(t["t_in"])).groupby(level=0).sum() for rid, t in base.items()}
    return pd.DataFrame(s).fillna(0.0).corr()


def book_metrics(base, stress) -> pd.DataFrame:
    rows = []
    for b, spec in BOOKS.items():
        q = spec["risk"] / 100
        c = fm.combine([base[r] for r in spec["rules"]], q)
        cs = fm.combine([stress[r] for r in spec["rules"]], q)
        rows.append({"book": b, "rules": " + ".join(spec["rules"]), "risk_pct": spec["risk"],
                     "trades": int(sum(len(base[r]["r"]) for r in spec["rules"])), "sharpe": c["sharpe"],
                     "total_pct": c["total_pct"], "total_pct_1.5x": cs["total_pct"], "mdd_pct": c["mdd_pct"],
                     "worst_day_pct": c["worst_day_pct"], "in_sample_mdd95": spec["mdd95"]})
    return pd.DataFrame(rows)


def prop_runs(w, trades_dir: Path, data: dict) -> list[dict]:
    """prop_sim on this window's trade files; the seal is lifted for this process only."""
    seal, load_ = ps.SEAL, ps._load
    ps.SEAL = int(utc(w.end + timedelta(days=2)).timestamp())
    ps._load = lambda sym, data_dir=None: data[sym]
    ps.paths_of.cache_clear()
    try:
        return _prop_runs(w, trades_dir)
    finally:
        ps.SEAL, ps._load = seal, load_
        ps.paths_of.cache_clear()


def _prop_runs(w, trades_dir: Path) -> list[dict]:
    start, end = int(utc(w.start).timestamp()), int(utc(w.end).timestamp())
    out = []
    for b, runs in PROP.items():
        keys = [key_of(r, w) for r in BOOKS[b]["rules"]]
        for lab, preset, over, gated in runs:
            o = ps.run({k: None for k in keys}, ps.rules_of({**over, "daily_loss_base": "day_start"}, preset),
                       start, end, trades_dir=trades_dir)
            g = o.get
            out.append({"book": b, "run": lab, "gated": gated, "starts": g("starts"), "phase1_pass_%": g("phase1_pass_%"),
                        "phase2_pass_%": g("phase2_pass_%"), "payout_%": g("payout_%"),
                        "breach_daily_%": g("breach_daily_%"), "breach_dd_%": g("breach_dd_%"),
                        "breach_asset_%": g("breach_asset_%"), "open_%": g("open_%"),
                        "days_to_payout_med": g("days_to_payout_med"), "max_day_loss_$": g("max_day_loss_$"),
                        "full_return_%": g("full_return_%")})
    return out


def gates(rules: pd.DataFrame, books: pd.DataFrame, prop: list[dict]) -> tuple[pd.DataFrame, dict]:
    pos = int((rules["net_R"] > 0).sum()) if "net_R" in rules else 0
    g5 = pos >= 4
    rows, verdict = [], {}
    for b in books.to_dict("records"):
        checks = [("G1 Sharpe >= 1.0", f"{b['sharpe']:.2f}", bool(b["sharpe"] >= 1.0)),
                  ("G2 total at 1.5x > 0", f"{b['total_pct_1.5x']:+.2f}%", bool(b["total_pct_1.5x"] > 0)),
                  ("G4 MDD <= in-sample MDD95", f"{b['mdd_pct']:.2f}% vs {b['in_sample_mdd95']:.2f}%",
                   bool(b["mdd_pct"] <= b["in_sample_mdd95"]))]
        for p in (p for p in prop if p["book"] == b["book"] and p["gated"]):
            br = (p["breach_daily_%"] or 0) + (p["breach_dd_%"] or 0) + (p["breach_asset_%"] or 0)
            checks.append((f"G3 0% breaches ({p['run']})", f"{br:.1f}% of {p['starts']} starts", bool(br == 0)))
        checks.append(("G5 >= 4/6 rules net R > 0", f"{pos}/6", g5))
        rows += [{"book": b["book"], "gate": n, "value": v, "result": "PASS" if ok else "FAIL"} for n, v, ok in checks]
        verdict[b["book"]] = "PASS" if all(ok for *_, ok in checks) else "FAIL"
    return pd.DataFrame(rows), verdict


def parity(base, w, trades_dir=OUT / "trades") -> list[str]:
    """Dry run: every rule's trades equal the research export's trades on the window's days."""
    bad = []
    for rid, t in base.items():
        df = pd.read_csv(Path(trades_dir) / f"{RULES[rid][2]}.csv")
        lo, hi = int(utc(w.start - timedelta(days=1)).timestamp()), int(utc(w.end + timedelta(days=1)).timestamp())
        df = df[(df["t_in"] >= lo) & (df["t_in"] < hi)]
        mine = pd.DataFrame({k: t[k] for k in ("t_in", "side", "r")})
        mine = mine[(mine["t_in"] >= lo) & (mine["t_in"] < hi)]
        if len(df) != len(mine) or not (df["t_in"].to_numpy() == mine["t_in"].to_numpy()).all() \
                or not (df["side"].to_numpy() == mine["side"].to_numpy()).all() \
                or not np.allclose(df["r"].to_numpy(), mine["r"].to_numpy(), atol=1e-9):
            bad.append(f"{rid}: {len(mine)} trades vs research {len(df)}")
    return bad


# ---- report ----------------------------------------------------------------------------------------------------
def md(df: pd.DataFrame, index=False) -> str:
    """A Markdown table (no tabulate dependency); floats to 3 decimals."""
    if not len(df):
        return "(none)"
    d = df.reset_index() if index else df
    cell = lambda v: f"{v:.3f}" if isinstance(v, float | np.floating) else "" if v is None else str(v)   # noqa: E731
    head = [str(c) for c in d.columns]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                      ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)])


def report(w, info, audit_rows, rules, corr, books, prop, gate_df, verdict, extra="") -> str:
    lines = [f"# {'Holdout' if w.holdout else 'DRY RUN (in-sample rehearsal)'} report: {w.start} .. {w.end}", "",
             f"generated: {datetime.now(UTC).isoformat(timespec='seconds')}"]
    lines += [f"{k}: {v}" for k, v in info.items()]
    lines += ["", "Costs: real BID+ASK spread + in-sample commission ($5/lot XAU, EUR, JPY; $0 NAS); stress 1.5x spread"
              " and commission. Rules and books exactly as docs/holdout_freeze_2025_2026.md.", "",
              "## Verdict", "", *[f"- **{b}: {v}**" for b, v in verdict.items()], "", "## Gates", "", md(gate_df), "",
              "## Rules", "", md(rules), "", "## Daily R correlation", "", md(corr, index=True), "",
              "## Books (fixed fractional per 1R)", "", md(books), "", "## Prop simulation (rolling Monday starts)", "",
              md(pd.DataFrame(prop)), "", "## Data audit", "", md(pd.DataFrame(audit_rows)), extra]
    return "\n".join(lines) + "\n"


def evaluate(w, data_dir=DATA, trades_dir=None) -> dict:
    base, stress, data = run_rules(w, data_dir)
    tdir = Path(trades_dir or OUT / ("trades_holdout" if w.holdout else "trades_holdout_dryrun"))
    export(base, tdir, w)
    rules = rule_stats(base, stress, w)
    books = book_metrics(base, stress)
    prop = prop_runs(w, tdir, data)
    gate_df, verdict = gates(rules, books, prop)
    return {"base": base, "rules": rules, "corr": daily_corr(base), "books": books, "prop": prop, "gates": gate_df,
            "verdict": verdict, "trades_dir": tdir}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm-one-shot-holdout", action="store_true")
    ap.add_argument("--audit-only", action="store_true", help="data audit of the 2025-2026 files (no returns)")
    ap.add_argument("--dry-run", action="store_true", help="the same pipeline on 2023-2024 + parity vs research")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    args = ap.parse_args(argv)
    if args.audit_only:
        ok, rows, problems = audit(HOLDOUT, args.data_dir)
        print(pd.DataFrame(rows).to_string(index=False) if rows else "(no symbol loaded)")
        print("\nAUDIT " + ("PASS" if ok else "FAIL:\n  " + "\n  ".join(problems)))
        return 0 if ok else 1
    if args.dry_run:
        w = DRY
        ok, rows, problems = audit(w, args.data_dir)
        res = evaluate(w, args.data_dir)
        bad = parity(res["base"], w)
        extra = "\n## Parity vs research exports\n\n" + ("all 6 rules identical" if not bad else "\n".join(bad))
        text = report(w, {"mode": "dry run", "head": git("rev-parse", "HEAD").stdout.strip()}, rows, res["rules"],
                      res["corr"], res["books"], res["prop"], res["gates"], res["verdict"], extra)
        out = OUT / f"{w.name}_report.md"
        out.write_text(text)
        print(text)
        print(f"wrote {out}; parity {'OK' if not bad else 'FAILED'}; audit {'PASS' if ok else problems}")
        return 0 if not bad else 1
    if not args.confirm_one_shot_holdout:
        raise SystemExit("refused: the holdout is one shot; pass --confirm-one-shot-holdout (or --audit-only / --dry-run)")
    rep = OUT / "holdout_2025_2026_report.md"
    if rep.exists():
        raise SystemExit(f"refused: {rep} exists; the holdout has been run (one shot)")
    info = freeze_check()
    ok, rows, problems = audit(HOLDOUT, args.data_dir)
    if not ok:
        raise SystemExit("refused: data audit failed:\n  " + "\n  ".join(problems))
    info["data_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                           for s in SYMS for p in year_paths(s, HOLDOUT, args.data_dir)}
    res = evaluate(HOLDOUT, args.data_dir)
    text = report(HOLDOUT, info, rows, res["rules"], res["corr"], res["books"], res["prop"], res["gates"], res["verdict"])
    rep.write_text(text)
    rep.chmod(0o444)
    print(text)
    print(f"wrote {rep} (read-only); trades in {res['trades_dir']}. Commit the report as is; nothing is re-tuned.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
