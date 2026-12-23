"""Block-bootstrap Monte Carlo of out-of-sample per-trade equity returns.

    python research/monte_carlo.py [--data ...]   # reruns the walk-forward, gates its meta OOS trades

Circular moving blocks (length ≈ √n unless block_len is set) keep losing streaks and volatility
clusters intact. Every path has as many trades as the out-of-sample record. Reports MDD95/99,
risk of ruin (a path ever touching -ruin_pct), and a bootstrap CI of the annualised per-trade Sharpe.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def _paths(r, block, iters, seed):
    np.random.seed(seed)
    n = len(r)
    mdd, low, final, sh = np.empty(iters), np.empty(iters), np.empty(iters), np.empty(iters)
    for it in range(iters):
        eq, peak, dd, lo, s, s2, k = 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0
        while k < n:
            start = np.random.randint(0, n)
            for b in range(block):
                if k >= n:
                    break
                x = r[(start + b) % n]
                eq *= 1.0 + x
                peak = max(peak, eq)
                dd = max(dd, 1.0 - eq / peak)
                lo = min(lo, eq)
                s += x
                s2 += x * x
                k += 1
        mean = s / n
        var = s2 / n - mean * mean
        mdd[it], low[it], final[it] = dd, lo, eq
        sh[it] = mean / math.sqrt(var) if var > 0 else 0.0
    return mdd, low, final, sh


def simulate(ret, trades_per_year: float, iters=10_000, block_len=0, ruin_pct=8.0, seed=7) -> dict:
    r = np.asarray(ret, dtype=np.float64)
    if len(r) < 2:
        return {"trades": int(len(r)), "skipped": "too few trades"}
    block = block_len or max(1, int(round(math.sqrt(len(r)))))
    mdd, low, final, sh = _paths(r, block, iters, seed)
    sh = sh * math.sqrt(trades_per_year)
    return {
        "trades": int(len(r)), "iters": iters, "block": block,
        "mdd50_pct": float(np.percentile(mdd, 50) * 100), "mdd95_pct": float(np.percentile(mdd, 95) * 100),
        "mdd99_pct": float(np.percentile(mdd, 99) * 100),
        "ror": float((low <= 1 - ruin_pct / 100).mean()),
        "final_median_pct": float((np.median(final) - 1) * 100),
        "sharpe_ci95": [float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))],
        "sharpe_p5": float(np.percentile(sh, 5)),
    }


def gate(mc: dict, promo: dict) -> tuple[bool, list[str]]:
    """Hard promotion rule: fail on any breach, whatever the backtest return."""
    why = []
    if mc.get("trades", 0) < promo["min_oos_trades"]:
        why.append(f"only {mc.get('trades', 0)} OOS trades < {promo['min_oos_trades']}")
    if "mdd95_pct" in mc:
        if mc["mdd95_pct"] > promo["mdd95_max_pct"]:
            why.append(f"MDD95 {mc['mdd95_pct']:.2f}% > {promo['mdd95_max_pct']}%")
        if mc["ror"] > promo["ror_max"]:
            why.append(f"risk of ruin {mc['ror']:.3f} > {promo['ror_max']}")
        if mc["sharpe_p5"] <= 0:
            why.append(f"Sharpe 5th percentile {mc['sharpe_p5']:.2f} <= 0 (not distinct from luck)")
    return not why, why


def trades_per_year(t0) -> float:
    t0 = np.asarray(t0)
    span = (t0.max() - t0.min()) / (365.25 * 86400) if len(t0) > 1 else 0
    return len(t0) / span if span > 0 else float(len(t0))


def main():
    import argparse
    import json
    from pathlib import Path

    from walk_forward import OUT, run

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", type=Path)
    _, _, _, res, cfg = run(ap.parse_args().data)
    p = cfg["promotion"]
    meta = res["meta"]
    mc = simulate(meta["_ret"], trades_per_year(meta["_t0"]), p["mc_iterations"], p["block_len"], p["ruin_pct"], p["mc_seed"])
    ok, why = gate(mc, p)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "monte_carlo.json").write_text(json.dumps({**mc, "gate": {"pass": ok, "reasons": why}}, indent=2))
    print(json.dumps(mc, indent=2))
    print("PASS" if ok else "FAIL: " + "; ".join(why))


if __name__ == "__main__":
    main()
