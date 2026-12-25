"""End-to-end on synthetic M1: events → purged walk-forward → account sim → Monte Carlo → ONNX parity."""
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from backtest import load_config
from export_onnx import PARITY_TOL, onnx_proba, to_onnx
from monte_carlo import simulate, trades_per_year
from msle.features import FEATURES
from walk_forward import feature_names, fit_with_threshold, fold_masks, proba, run


@pytest.fixture(scope="module")
def m1_path(tmp_path_factory):
    rng = np.random.default_rng(42)
    start = int(datetime(2027, 1, 4, tzinfo=UTC).timestamp())
    t = start + 60 * np.arange(150 * 1440, dtype=np.int64)
    t = t[(((t // 86400) + 3) % 7) < 5]                       # Mon–Fri only (1970-01-01 was a Thursday)
    n = len(t)
    vol = 0.25 * np.exp(np.convolve(rng.normal(0, 0.35, n), np.ones(240) / 240 ** 0.5, "same"))
    ret = rng.normal(0, vol) + rng.choice([0, 1], n, p=[0.995, 0.005]) * rng.normal(0, 3.0, n)
    c = 2650 + np.cumsum(ret)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.exponential(vol * 0.5)
    l = np.minimum(o, c) - rng.exponential(vol * 0.5)
    sp = rng.uniform(0.3, 0.6, n)
    df = pl.DataFrame({"ts": t * 1000, "bid_o": o, "bid_h": h, "bid_l": l, "bid_c": c,
                       "ask_o": o + sp, "ask_h": h + sp, "ask_l": l + sp, "ask_c": c + sp,
                       "volume": rng.choice([0.0, 0.5, 2.0], n), "spread": sp})
    df = df.with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC"))
    p = tmp_path_factory.mktemp("data") / "xauusd_m1_2027.parquet"
    df.write_parquet(p)
    return p


@pytest.fixture(scope="module")
def result(m1_path):
    cfg = load_config()
    cfg.update(train="2mo", test="1mo", min_val_trades=5)
    cfg["lgbm"] = {**cfg["lgbm"], "n_estimators": 40, "min_child_samples": 20}
    return run([m1_path], cfg)


def test_events_and_folds(result):
    ev, oos, folds, res, cfg = result
    assert len(ev["t0"]) > 100 and ev["X"].shape[1] == len(FEATURES) - 1 == len(feature_names(cfg))
    assert "spread_atr" not in feature_names(cfg)                      # excluded by default
    assert np.isfinite(ev["X"]).all() and set(np.unique(ev["y"])) <= {0, 1}
    assert len(folds) >= 3 and oos.height > 0
    assert (ev["t1"] > ev["t0"]).all()


def test_no_training_label_overlaps_its_test_fold(result):
    ev, oos, folds, _, cfg = result
    emb = cfg["embargo_h"] * 3600
    for f in folds:
        train, test = fold_masks(ev["t0"], ev["t1"], f["train_start"], f["test_start"], f["test_end"], emb)
        assert not (train & test).any()
        if train.any() and test.any():
            assert ev["t1"][train].max() < ev["t0"][test].min() - emb


def test_account_sim_and_monte_carlo_run(result):
    _, _, _, res, _ = result
    for k in ("meta", "primary"):
        assert res[k]["trades"] >= 0
    p = res["primary"]
    mc = simulate(p["_ret"], trades_per_year(p["_t0"]), iters=1000)
    assert 0 <= mc["mdd95_pct"] <= 100 and 0 <= mc["ror"] <= 1


def test_onnx_matches_lightgbm(result):
    ev, _, _, _, cfg = result
    model, th, info = fit_with_threshold(ev["X"], ev["y"], ev["r_net"], ev["t0"], ev["t1"], cfg)
    assert model is not None and cfg["p_grid"][0] <= th <= cfg["p_grid"][1] or info.get("threshold_fallback")
    blob = to_onnx(model, ev["X"].shape[1])
    diff = np.abs(onnx_proba(blob, ev["X"]) - proba(model, ev["X"])).max()
    assert diff <= PARITY_TOL


@pytest.mark.parametrize("trigger", ["displacement", "displacement_pullback", "vwap_fade", "asian_sweep", "session_orb"])
@pytest.mark.parametrize("tf", ["5m", "15m"])
def test_every_trigger_and_timeframe_builds_events(m1_path, trigger, tf):
    from backtest import load_m1
    from msle.config import load_session
    from walk_forward import build_events
    cfg = {**load_config(), "trigger": trigger, "timeframe": tf}
    ev = build_events(load_m1([m1_path]), cfg, load_session())
    assert len(ev["t0"]) > 0 and np.isfinite(ev["X"]).all() and np.isfinite(ev["entry"]).all()
    assert (ev["t1"] > ev["t0"]).all()
    if trigger == "vwap_fade":                          # fades trade against a stretched close
        assert (np.sign(ev["X"][:, feature_names(cfg).index("vwap_z")]) == -ev["side"]).all()


def test_spread_override_sets_cost_and_feature(m1_path):
    from backtest import load_m1
    from msle.config import load_session
    from walk_forward import apply_spread_override, build_events
    m1 = load_m1([m1_path])
    tight = apply_spread_override(m1, 0.05)
    assert np.allclose((tight["ask_c"] - tight["bid_c"]).to_numpy(), 0.05)
    cfg = {**load_config(), "spread_override": 0.05}
    wide, narrow = build_events(m1, load_config(), load_session()), build_events(m1, cfg, load_session())
    assert narrow["r_net"].mean() > wide["r_net"].mean()   # same signals, cheaper fills (floor 0.10 not applied)


@pytest.mark.parametrize("model", ["logreg", "lightgbm"])
def test_logreg_and_breakeven_export_with_parity(m1_path, model):
    from msle.config import load_session
    from walk_forward import breakeven_p, build_events, take_mask
    from msle.features import FEATURES_CTX
    from backtest import load_m1
    cfg = {**load_config(), "context_features": True, "model": model, "threshold": "breakeven"}
    cfg["lgbm"] = {**cfg["lgbm"], "n_estimators": 40, "min_child_samples": 20}
    ev = build_events(load_m1([m1_path]), cfg, load_session())
    assert ev["X"].shape[1] == len(FEATURES_CTX) - 1 and np.isfinite(ev["X"]).all()
    assert list(feature_names(cfg)) == [n for n in FEATURES_CTX if n != "spread_atr"]
    m, th, info = fit_with_threshold(ev["X"], ev["y"], ev["r_net"], ev["t0"], ev["t1"], cfg)
    assert th == "breakeven" and m is not None
    blob = to_onnx(m, ev["X"].shape[1])
    p = onnx_proba(blob, ev["X"])
    assert np.abs(p - proba(m, ev["X"])).max() <= PARITY_TOL
    be = breakeven_p(ev["comm_r"], cfg["tp_atr"] / cfg["sl_atr"])
    assert (take_mask(p, th, ev["comm_r"], cfg) == (p > be)).all() and 0.4 < be.mean() < 0.45   # b = 1.5


def test_locked_eval_runs_and_rules_are_subsets(m1_path):
    from backtest import load_m1
    from locked_eval import TREND_EFF, evaluate, locked_config, rule_masks
    from msle.config import load_session
    cfg = {**locked_config(), "train": "2mo", "min_val_trades": 5}
    table, verdicts = evaluate(load_m1([m1_path]), (2027,), cfg=cfg)
    assert set(verdicts) == {"trend_eff", "logreg"} and all("pass" in v for v in verdicts.values())
    assert set(table["rule"]) == {"every signal", "trend_eff", "logreg", "every signal (logreg months)"}
    from walk_forward import build_events
    ev = build_events(load_m1([m1_path]), cfg, load_session())
    masks = rule_masks(ev, cfg)
    te_sel = masks["trend_eff"][0]
    assert ((ev["trend_eff"][te_sel] >= TREND_EFF[0]) & (ev["trend_eff"][te_sel] <= TREND_EFF[1])).all()
    took, tested = masks["logreg"]
    assert not (took & ~tested).any() and tested.any()
