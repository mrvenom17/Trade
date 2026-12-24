"""Train the challenger, stress it, export ONNX + metadata, and optionally promote it to champion.

    python research/export_onnx.py [--data ...] [--promote]

1. Walk-forward out-of-sample run (research/walk_forward.py) → meta-filtered account sim.
2. Monte Carlo gate (research/monte_carlo.py) on those OOS per-trade returns.
3. Final model on the latest `train` window of events, threshold chosen the same way.
4. models/challenger.onnx + models/challenger.json. ONNX probabilities must match LightGBM
   on the OOS feature rows (max abs diff <= PARITY_TOL), or nothing is written.
5. --promote: copy to models/champion.onnx + models/metadata.json, only if the Monte Carlo gate
   passes and the challenger beats the current champion on net EV, profit factor and MDD95.
   ponytail: the champion's figures come from its own OOS period. The same-ticks replay of both
   models is the Phase 3 --sim gate.
"""
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl
from sklearn.pipeline import Pipeline
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

from backtest import DATA, ROOT
from monte_carlo import gate, simulate, trades_per_year
from msle.features import CONTEXT_WARMUP_DAYS, WARMUP_BARS
from walk_forward import _public, cli, feature_names, fit_with_threshold, proba, run, tf_minutes

MODELS = ROOT / "models"
PARITY_TOL = 1e-5


def sha256(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def to_onnx(model, n_features: int) -> bytes:
    """LightGBM via onnxmltools; a scikit-learn Pipeline (scaler + logreg) via skl2onnx, so the scaling is
    inside the graph. Both: input "input" float32 [n, n_features], output "probabilities" (no ZipMap)."""
    types = [("input", FloatTensorType([None, n_features]))]
    if isinstance(model, Pipeline):
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType as SkFloat
        onx = convert_sklearn(model, initial_types=[("input", SkFloat([None, n_features]))], options={id(model.steps[-1][1]): {"zipmap": False}},
                              target_opset={"": 15, "ai.onnx.ml": 3})
    else:
        onx = convert_lightgbm(model, initial_types=types, zipmap=False, target_opset=15)
    return onx.SerializeToString()


def onnx_proba(blob: bytes, X: np.ndarray) -> np.ndarray:
    s = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    return s.run(["probabilities"], {"input": X.astype(np.float32)})[0][:, 1]     # live reads the same output


def beats(ch: dict, champ: dict) -> tuple[bool, list[str]]:
    a, b = ch["oos"], champ["oos"]
    why = [f"{k} {a[k]:.4f} vs champion {b[k]:.4f}" for k in ("ev_r", "pf") if not a[k] > b[k]]
    if not ch["monte_carlo"]["mdd95_pct"] < champ["monte_carlo"]["mdd95_pct"]:
        why.append(f"MDD95 {ch['monte_carlo']['mdd95_pct']:.2f}% vs champion {champ['monte_carlo']['mdd95_pct']:.2f}%")
    return not why, why


def main():
    args, cfg = cli(__doc__, lambda ap: ap.add_argument("--promote", action="store_true"))
    paths = sorted(args.data or DATA.glob("xauusd_m1_*.parquet"))

    ev, oos, folds, res, cfg = run(paths, cfg)
    promo, meta = cfg["promotion"], res["meta"]
    mc = simulate(meta["_ret"], trades_per_year(meta["_t0"]), promo["mc_iterations"], promo["block_len"],
                  promo["ruin_pct"], promo["mc_seed"])
    mc_ok, mc_why = gate(mc, promo)

    last = int(ev["t0"].max())
    start = int(pl.Series([datetime.fromtimestamp(last, UTC)]).dt.offset_by("-" + cfg["train"]).dt.epoch("s")[0])
    w = ev["t0"] >= start
    model, th, info = fit_with_threshold(ev["X"][w], ev["y"][w], ev["r_net"][w], ev["t0"][w], ev["t1"][w], cfg)
    if model is None:
        raise SystemExit(f"final fit failed: {info}")

    names = feature_names(cfg)
    blob = to_onnx(model, len(names))
    Xc = ev["X"][oos["i"].to_numpy()] if oos.height else ev["X"][w]
    diff = float(np.abs(onnx_proba(blob, Xc) - proba(model, Xc)).max())
    if diff > PARITY_TOL:
        raise SystemExit(f"ONNX parity failed: max |Δp| = {diff:.2e} > {PARITY_TOL}")

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    md = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"), "git_commit": git,
        "feature_names": list(names), "model": cfg.get("model", "lightgbm"),
        "threshold_rule": "breakeven" if th == "breakeven" else "fixed_p",
        "p_threshold": None if th == "breakeven" else th,      # breakeven: p > (1 + c_R) / (1 + tp_atr / sl_atr)
        "warmup_bars": WARMUP_BARS,
        "context_warmup_trading_days": CONTEXT_WARMUP_DAYS if cfg.get("context_features") else 0,
        "timeframe_min": tf_minutes(cfg), "atr_period": cfg["atr_period"],
        "strategy": {"name": cfg["trigger"], "k": cfg["displacement_k"], "trend_filter": cfg.get("trend_filter", "none"),
                     **({"pullback_frac": cfg["pullback_frac"], "pullback_bars": cfg["pullback_bars"]}
                        if cfg["trigger"] == "displacement_pullback" else {}),
                     **({"vwap_z_min": cfg["vwap_z_min"]} if cfg["trigger"] == "vwap_fade" else {}),
                     **({"orb_minutes": cfg["orb_minutes"]} if cfg["trigger"] == "session_orb" else {}),
                     **({"asian_range_utc": cfg["asian_range_utc"]} if cfg["trigger"] == "asian_sweep" else {})},
        "barriers": {k: cfg[k] for k in ("sl_atr", "tp_atr", "max_hold_min")},
        "costs": {**{k: cfg[k] for k in ("spread_floor", "commission_per_lot", "contract_size")},
                  "spread_override": cfg.get("spread_override")},
        "train_range": [datetime.fromtimestamp(start, UTC).isoformat(), datetime.fromtimestamp(last, UTC).isoformat()],
        "final_fit": info, "data_sha256": sha256(paths), "model_sha256": hashlib.sha256(blob).hexdigest(),
        "onnx_parity_max_abs": diff,
        "model_params": cfg["logreg"] if cfg.get("model") == "logreg" else cfg["lgbm"],
        "oos": _public(meta), "oos_primary": _public(res["primary"]), "folds": len(folds),
        "monte_carlo": mc, "mc_gate": {"pass": mc_ok, "reasons": mc_why},
    }
    MODELS.mkdir(exist_ok=True)
    (MODELS / "challenger.onnx").write_bytes(blob)
    (MODELS / "challenger.json").write_text(json.dumps(md, indent=2, default=float))
    print(f"challenger: {cfg.get('model', 'lightgbm')}, {th if th == 'breakeven' else f'p>={th:.2f}'}, OOS {md['oos']}, MC {mc}, parity {diff:.1e}")
    print("Monte Carlo gate:", "PASS" if mc_ok else "FAIL: " + "; ".join(mc_why))

    if args.promote:
        champ = MODELS / "metadata.json"
        ok, why = mc_ok, list(mc_why)
        if ok and champ.exists() and (MODELS / "champion.onnx").exists():
            ok, why = beats(md, json.loads(champ.read_text()))
        if not ok:
            raise SystemExit("not promoted: " + "; ".join(why))
        shutil.copyfile(MODELS / "challenger.onnx", MODELS / "champion.onnx")
        shutil.copyfile(MODELS / "challenger.json", champ)
        print("promoted challenger → champion.onnx")


if __name__ == "__main__":
    main()
