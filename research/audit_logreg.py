"""Read-only forensic audit of the locked 2020-2024 logreg result (research/locked_eval.py).

    python research/audit_logreg.py [--data ...] [--perms 10000]

Changes nothing: same data window, setup, config and code path as locked_eval (build_events → walk_forward →
per-year account sim). It first asserts it reproduces the locked trades, then reports:
  1. separation: kept vs rejected signals (Welch t, permutation p), AUC and Brier skill per year
  2. one continuous account 2020-2024 (no yearly resets), and the 10,000-path block-bootstrap Monte Carlo
  3. what the model learned: standardized coefficients across folds, long/short, spread_atr, session window,
     and 2023 in detail
Brier skill uses each fold's training base rate as the reference (as in ml_stage1). Nothing touches 2025-2026.
"""
import argparse
import dataclasses
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from scipy.stats import ttest_ind

from backtest import auc, load_m1, profit_factor, sharpe, simulate_account, summarize, windows
from locked_eval import END, START, locked_config
from monte_carlo import simulate, trades_per_year
from msle.config import load_risk, load_session
from walk_forward import build_events, date_range, feature_names, fit_with_threshold, fold_masks, proba, walk_forward

LONDON = ZoneInfo("Europe/London")


def perm_p(a, b, n, rng) -> tuple[float, float]:
    """Permutation p of mean(a) - mean(b): (one-sided a > b, two-sided)."""
    x, k, d = np.r_[a, b], len(a), a.mean() - b.mean()
    sims = np.empty(n)
    for i in range(n):
        s = rng.permutation(x)
        sims[i] = s[:k].mean() - s[k:].mean()
    return float((1 + (sims >= d).sum()) / (n + 1)), float((1 + (np.abs(sims) >= abs(d)).sum()) / (n + 1))


def stats(r) -> str:
    r = np.asarray(r)
    if not len(r):
        return "n=0"
    return f"n={len(r):4d}  win {100 * (r > 0).mean():5.1f}%  EV {r.mean():+.3f}R  PF {profit_factor(r):.2f}"


def separation(name, a, b, perms, rng):
    t = ttest_ind(a, b, equal_var=False)
    p1, p2 = perm_p(a, b, perms, rng)
    print(f"  {name}: diff {a.mean() - b.mean():+.3f}R  Welch t={t.statistic:.2f} (df {t.df:.0f}, p2={t.pvalue:.4f}, "
          f"p1={t.pvalue / 2 if t.statistic > 0 else 1 - t.pvalue / 2:.4f})  permutation p1={p1:.4f} p2={p2:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    ap.add_argument("--perms", type=int, default=10_000)
    args = ap.parse_args()
    rng = np.random.default_rng(7)
    years = tuple(range(int(START[:4]), int(END[:4]) + 1))
    cfg, session = locked_config(), load_session()
    m1 = date_range(load_m1(args.data), START, END)
    ev = build_events(m1, cfg, session)
    assert np.all(np.diff(ev["t0"]) >= 0)
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    b = cfg["tp_atr"] / cfg["sl_atr"]
    names = feature_names(cfg)
    n_ev = len(ev["t0"])

    # ---- the locked walk-forward, plus a refit of every fold for its coefficients and base rate --------------
    oos, _ = walk_forward(ev, cfg)
    prob, fold = np.full(n_ev, np.nan), np.full(n_ev, -1)
    prob[oos["i"].to_numpy()], fold[oos["i"].to_numpy()] = oos["prob"].to_numpy(), oos["fold"].to_numpy()
    tested = fold >= 0
    took = np.zeros(n_ev, dtype=bool)
    took[oos.filter("take")["i"].to_numpy()] = True
    base0 = np.full(n_ev, np.nan)
    coefs = []
    t0, t1 = ev["t0"], ev["t1"]
    for k, (tr0, te0, te1) in enumerate(windows(int(t0.min()), int(t0.max()), cfg["train"], cfg["test"])):
        train, test = fold_masks(t0, t1, tr0, te0, te1, cfg["embargo_h"] * 3600)
        model, _, _ = fit_with_threshold(ev["X"][train], ev["y"][train], ev["r_net"][train], t0[train], t1[train], cfg)
        if model is None or not test.any():
            continue
        assert np.allclose(proba(model, ev["X"][test]), prob[test], atol=1e-12), f"fold {k} refit differs"
        coefs.append(model.named_steps["logreg"].coef_[0])
        base0[test] = ev["y"][train].mean()
    coefs = np.array(coefs)

    # ---- the 276 trades: per-year fresh account sim of the kept signals, exactly as locked_eval -------------
    yr = pl.from_epoch(pl.Series(t0), time_unit="s").dt.year().to_numpy()
    sim = np.zeros(n_ev, dtype=bool)
    for y in years:
        idx = np.flatnonzero(took & (yr == y))
        taken, _ = simulate_account(t0[idx], t1[idx], ev["day"][idx], ev["r_net"][idx], ev["comm_r"][idx],
                                    np.full(len(idx), np.nan), L, b)
        sim[idx[taken]] = True
    r = ev["r_net"]
    rej = tested & ~took
    print(f"reproduced locked logreg: {sim.sum()} trades, EV {r[sim].mean():+.4f}R; {tested.sum()} OOS signals, "
          f"{took.sum()} kept by the model, {rej.sum()} rejected; {len(coefs)} folds")
    assert sim.sum() == 276 and abs(r[sim].mean() - 0.09284) < 1e-4, "does not match the locked result"

    # ---- 1. separation -------------------------------------------------------------------------------------
    print("\n1. SEPARATION (net R per signal, OOS months only)")
    print(f"  kept by model   {stats(r[took])}\n  276 traded      {stats(r[sim])}\n  rejected        {stats(r[rej])}"
          f"\n  every signal    {stats(r[tested])}")
    separation("kept (all) vs rejected", r[took], r[rej], args.perms, rng)
    separation("276 traded vs rejected", r[sim], r[rej], args.perms, rng)
    y_ = ev["y"].astype(float)
    print("\n  year  signals  kept  base_rate  AUC(pooled)  AUC(mean in-fold)  Brier   Brier_ref  skill")
    for lab, m in [*((str(y), tested & (yr == y)) for y in years), ("all", tested)]:
        fa = [auc(y_[m & (fold == f)], prob[m & (fold == f)]) for f in np.unique(fold[m])]
        bs, b0 = ((prob[m] - y_[m]) ** 2).mean(), ((base0[m] - y_[m]) ** 2).mean()
        print(f"  {lab:>4}  {m.sum():7d}  {took[m].sum():4d}  {y_[m].mean():9.3f}  {auc(y_[m], prob[m]):11.3f}  "
              f"{np.nanmean(fa):17.3f}  {bs:.4f}  {b0:.4f}  {1 - bs / b0:+.4f}")

    # ---- 2. one continuous account -------------------------------------------------------------------------
    idx = np.flatnonzero(took)
    taken, ret = simulate_account(t0[idx], t1[idx], ev["day"][idx], r[idx], ev["comm_r"][idx],
                                  np.full(len(idx), np.nan), L, b)
    ti = idx[taken]
    s = summarize(r[ti], ret, ev["day"][ti])
    eq = np.cumprod(1 + ret)
    first = np.datetime64(int(t0[tested].min()), "s").astype("datetime64[D]")
    bdays = int(np.busday_count(first, np.datetime64("2025-01-01")))
    _, inv = np.unique(ev["day"][ti], return_inverse=True)
    daily = np.r_[np.bincount(inv, weights=ret), np.zeros(max(bdays - inv.max() - 1, 0))]
    span_y = (t0[ti].max() - t0[ti].min()) / (365.25 * 86400)
    print(f"\n2. CONTINUOUS ACCOUNT {first}..{END} (no yearly resets, 0.5% risk, daily cap + tilt, overall floor off)")
    print(f"  {stats(r[ti])}  total {s['total_pct']:+.2f}% ({((1 + s['total_pct'] / 100) ** (1 / span_y) - 1) * 100:+.2f}%/yr "
          f"over {span_y:.2f}y)  MDD {s['mdd_pct']:.2f}%  lowest equity {(eq.min() - 1) * 100:+.2f}% vs start")
    print(f"  Sharpe (daily, {bdays} weekdays incl. no-trade days, x sqrt252) {sharpe(daily):.2f}   "
          f"per-trade annualised {r[ti].mean() / r[ti].std() * np.sqrt(trades_per_year(t0[ti])):.2f}")
    if taken.sum() != 276:
        print(f"  (continuous sim took {taken.sum()} trades vs 276 with yearly resets)")
    mc = simulate(ret, trades_per_year(t0[ti]), iters=10_000, ruin_pct=8.0)
    print(f"  Monte Carlo {mc['iters']} paths, block {mc['block']}: MDD50 {mc['mdd50_pct']:.2f}%  MDD95 {mc['mdd95_pct']:.2f}%"
          f"  MDD99 {mc['mdd99_pct']:.2f}%  P(touch -8% from start) {mc['ror']:.4f}  median final {mc['final_median_pct']:+.2f}%"
          f"  Sharpe 95% CI [{mc['sharpe_ci95'][0]:.2f}, {mc['sharpe_ci95'][1]:.2f}]")

    # ---- 3. what it learned --------------------------------------------------------------------------------
    print(f"\n3a. STANDARDIZED COEFFICIENTS over {len(coefs)} folds (StandardScaler inside each fold; + = raises P(win))")
    print("  feature        mean     sd   mean/sd  folds>0")
    for j in np.argsort(-np.abs(coefs.mean(0))):
        c = coefs[:, j]
        print(f"  {names[j]:12s} {c.mean():+.3f}  {c.std():.3f}  {c.mean() / c.std():+6.2f}  {(c > 0).mean() * 100:5.0f}%")

    side = ev["side"]
    print("\n3b. LONG vs SHORT")
    for lab, m in (("kept", took), ("276 traded", sim), ("rejected", rej), ("every signal", tested)):
        print(f"  {lab:12s} long  {stats(r[m & (side > 0)])}\n  {'':12s} short {stats(r[m & (side < 0)])}")
    for sd, nm in ((1, "long"), (-1, "short")):
        m = tested & (side == sd)
        print(f"  model keeps {took[m].mean() * 100:.1f}% of {nm} signals ({took[m].sum()}/{m.sum()})")

    j = names.index("spread_atr")
    q = (10, 25, 50, 75, 90)
    print(f"\n3c. spread_atr quantiles {q} (spread is a constant 0.25 here, so this is 0.25 / ATR: inverse volatility)")
    for lab, m in (("kept", took), ("rejected", rej)):
        print(f"  {lab:9s} " + "  ".join(f"{v:.4f}" for v in np.percentile(ev["X"][m, j], q)))
    hour = np.array([np.datetime64(int(x), "s").astype(object).replace(tzinfo=ZoneInfo("UTC")).astimezone(LONDON).hour
                     for x in t0])
    win = np.where(hour < 12, "London 08-11", "NY overlap 13-16:30")
    print("\n   session window (London local time)")
    for w in ("London 08-11", "NY overlap 13-16:30"):
        for lab, m in (("kept", took), ("rejected", rej)):
            print(f"  {w:20s} {lab:9s} {stats(r[m & (win == w)])}")

    print("\n3d. 2023")
    y23 = yr == 2023
    for lab, m in (("276 traded", sim), ("kept", took), ("rejected", rej), ("every signal", tested)):
        print(f"  {lab:12s} {stats(r[m & y23])}")
    for lab, m in (("long", side > 0), ("short", side < 0), ("London 08-11", win == "London 08-11"),
                   ("NY 13-16:30", win != "London 08-11")):
        print(f"  traded {lab:12s} {stats(r[sim & y23 & m])}   | every signal {stats(r[tested & y23 & m])}")
    mon = pl.from_epoch(pl.Series(t0), time_unit="s").dt.month().to_numpy()
    print("  traded by month: " + "  ".join(f"{mo}:{(sim & y23 & (mon == mo)).sum()}/{r[sim & y23 & (mon == mo)].sum():+.1f}R"
                                            for mo in range(1, 13)))
    reasons, cnt = np.unique(ev["reason"][sim & y23], return_counts=True)
    print("  traded exits: " + ", ".join(f"{x}: {c}" for x, c in zip(reasons, cnt))
          + "   (all years: " + ", ".join(f"{x}: {c}" for x, c in zip(*np.unique(ev["reason"][sim], return_counts=True))) + ")")


if __name__ == "__main__":
    main()
