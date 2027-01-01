"""Shadow meta-labeler: fail-open (Model 0 tickets untouched), causal + sign-aligned features identical in the live
feed and the research arrays, the pre-trade / outcome log, the purged splitter and the frozen promotion gate."""
import copy
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from msle import copilot as cp
from msle import shadow_meta as sm
from test_copilot_week1 import NEWS, PROFILE, STRATS, Feed

GOTOBI_NOW = datetime(2027, 1, 5, 0, 56, tzinfo=UTC)


def nas_feed():
    t0 = int(datetime(2027, 1, 5, 14, 0, tzinfo=UTC).timestamp())
    return Feed(datetime(2027, 1, 5, 15, 6, tzinfo=UTC), 1.0, px=21000.0, amp=50.0, move=(t0, t0 + 3600, 60.0))


def model0(snap):
    return [{k: v for k, v in t.items() if k != "shadow"} for t in snap["tickets"]]


@pytest.mark.parametrize("feed", [lambda: Feed(GOTOBI_NOW, 0.012), nas_feed])
def test_shadow_failure_leaves_the_model0_ticket_exactly_as_it_is(monkeypatch, feed):
    ok = cp.snapshot(PROFILE, STRATS, feed(), [], NEWS)
    assert ok["tickets"] and all(t["shadow"] is not None for t in ok["tickets"])

    def boom(*a, **k):
        raise RuntimeError("forced shadow failure")
    monkeypatch.setattr(sm, "score", boom)
    bad = cp.snapshot(PROFILE, STRATS, feed(), [], NEWS)
    assert all(t["shadow"] is None for t in bad["tickets"])
    assert model0(bad) == model0(ok)
    monkeypatch.setattr(sm, "load_model", boom)                       # the model file unreadable: same
    assert model0(cp.snapshot(PROFILE, STRATS, feed(), [], NEWS)) == model0(ok)


def test_shadow_reads_a_copy_and_adds_only_its_badge(monkeypatch):
    f = Feed(GOTOBI_NOW, 0.012)
    b = f.bars("USDJPY.pro")
    p = STRATS.strategies["gotobi_postfix_short"]
    sig = cp.atr_rules.signal("gotobi_postfix_short", p.model_dump(), b, f.now())
    acct = cp.account(PROFILE, [], {p.symbol: f.quote(p.symbol)}, f.now())
    t = cp.ticket(sig, p, PROFILE, acct, f.quote(p.symbol), None, [], f.now())
    before = copy.deepcopy(t)
    badge = cp.shadow(t, p, b, f.quote(p.symbol), write=False)
    assert t == before and badge["archetype"] == "calendar_flow" and badge["p_win_logreg"] is None   # Gotobi: log only
    nas = [x for x in cp.snapshot(PROFILE, STRATS, nas_feed(), [], NEWS)["tickets"] if x["strategy"] == "nas100_open_mom"][0]
    s = nas["shadow"]
    assert 0 < s["p_win_logreg"] < 1 and 0 < s["p_win_gbdt"] < 1 and np.isfinite(s["expected_r"])
    assert nas["approved"] and nas["lots"] > 0                         # the badge never gates


def test_features_are_causal_and_sign_aligned():
    f = Feed(GOTOBI_NOW, 0.012)
    b = {k: v.copy() for k, v in f.b.items()}
    t = int(datetime(2027, 1, 5, 0, 55, tzinfo=UTC).timestamp())
    x = sm.features(b, t, 1, 0.2)
    assert all(np.isfinite(v) for v in x.values())
    j = np.searchsorted(b["ts"], t - 60, side="right")
    for k in ("bid_h", "bid_l", "bid_c"):                              # the bar opening at t and later: changed
        b[k][j:] += 5.0
    assert sm.features(b, t, 1, 0.2) == x                              # no look-ahead
    y = sm.features(f.b, t, -1, 0.2)
    for k in ("trend_efficiency", "range_position", "aligned_return_15", "aligned_ema_dist_atr"):
        assert y[k] == pytest.approx(-x[k])
    for k in ("atr_percentile", "volatility_ratio", "stop_distance_atr"):
        assert y[k] == pytest.approx(x[k])


def test_live_replay_features_equal_the_research_features():
    lab = pytest.importorskip("meta_label_lab")
    rows = []
    for sid in ("xau_ny_mom", "nas100_open_mom", "usdjpy_lon_trend_mom", "eurusd_fade_short", "gotobi_postfix_short"):
        sym, ins, _ = lab.SOURCES[sid]
        path = lab.TR / f"{ins}.csv"
        if not path.exists() or not (lab.DATA / f"{sym.lower()}_m1_2024.parquet").exists():
            pytest.skip("research exports / data not on disk")
        tr = pd.read_csv(path)
        rows += [(sid, sym, x) for x in tr[(tr["t_in"] > 1_717_200_000) & (tr["t_in"] < 1_733_000_000)].head(3).itertuples()]
    full = {}
    for sid, sym, x in rows:
        b = full.setdefault(sym, lab.bars(sym))
        research = sm.features(b, int(x.t_in), int(x.side), float(x.R))
        feed = cp.ReplayFeed(lab.DATA, datetime.fromtimestamp(int(x.t_in) + 120, UTC))
        live = sm.features(feed.bars({"USATECHIDXUSD": "NAS100.pro"}.get(sym, f"{sym}.pro")), int(x.t_in), int(x.side),
                           float(x.R))
        assert live == pytest.approx(research, rel=1e-9, abs=1e-12), (sid, x.t_in)


def test_pre_trade_log_once_per_ticket_then_outcome_join(tmp_path, monkeypatch):
    log = tmp_path / "shadow.jsonl"
    monkeypatch.setenv("MSLE_SHADOW_LOG", str(log))
    sm._logged.cache_clear()
    for _ in range(3):                                                  # the dashboard refreshes: one record
        snap = cp.snapshot(PROFILE, STRATS, nas_feed(), [], NEWS)
        t = snap["tickets"][0]
        sm.observe(dict(t), nas_feed().b, {"bid": 21060.0, "ask": 21061.0}, 0.01, write=True)
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["kind"] for r in recs] == ["pre_trade"] and recs[0]["spread_pips"] == pytest.approx(10.0)
    assert recs[0]["model0_lots"] == t["lots"] and set(recs[0]["features"]) == set(sm.FEATURES)
    sm.attach_outcome(t["id"], 1.25, 7.8)
    rep = pytest.importorskip("meta_label_report")
    d = rep.joined(log)
    assert len(d) == 1 and d["net_pnl_r"].iloc[0] == 1.25 and d["label"].iloc[0] == 1
    g, v = rep.audit(d, sm.load_model())
    assert set(v.values()) == {"FAIL"} and "1" in g.loc[g["gate"].str.startswith("P1"), "value"].iloc[0]
    sm._logged.cache_clear()


def test_replay_and_test_feeds_never_write_the_live_log(tmp_path, monkeypatch):
    log = tmp_path / "shadow.jsonl"
    monkeypatch.setenv("MSLE_SHADOW_LOG", str(log))
    cp.snapshot(PROFILE, STRATS, nas_feed(), [], NEWS)
    assert not log.exists()


def test_promotion_gate_passes_only_a_genuinely_better_head():
    rep = pytest.importorskip("meta_label_report")
    art = sm.load_model()
    rng = np.random.default_rng(1)
    n = 400
    t0 = int(datetime(2027, 1, 4, tzinfo=UTC).timestamp())
    good = rng.random(n) < 0.5
    th = art["groups"]["momentum_trend"]["thresholds"]
    d = pd.DataFrame({"archetype": "momentum_trend", "symbol": rng.choice(["NAS100.pro", "USDJPY.pro"], n),
                      "event_start": t0 + np.arange(n) * 86400 // 2, "net_pnl_r": np.where(good, 1.0, -1.0)})
    d["label"] = good.astype(int)
    d["p_win_logreg"] = np.where(good, 0.75, 0.25)                      # informative and calibrated
    d["p_win_gbdt"] = 0.5
    d["expected_r"] = np.where(good, th["huber"]["median"] + 1, th["huber"]["median"] - 1)
    g, v = rep.audit(d, art)
    assert v["logreg"] == "PASS" and v["gbdt"] == "FAIL" and v["huber"] == "PASS"


def test_purged_walk_forward_has_no_overlap_across_segments():
    lab = pytest.importorskip("meta_label_lab")
    rng = np.random.default_rng(0)
    start = np.sort(rng.integers(1_577_836_800, 1_798_675_200, 3000))
    ev = pd.DataFrame({"event_start": start, "event_end": start + rng.integers(600, 3 * 86400, 3000)})
    ev["year"] = pd.to_datetime(ev["event_start"], unit="s", utc=True).dt.year
    n = 0
    for y, fit, val, cal, test in lab.folds(ev):
        n += 1
        assert (test["year"] == y).all()
        for a, b in ((fit, val), (val, cal), (cal, test), (fit, test)):
            assert a["event_end"].max() < b["event_start"].min() - lab.EMBARGO or a is cal
        assert cal["event_end"].max() < test["event_start"].min() - lab.EMBARGO
    assert n == 5


def test_frozen_artifact_matches_its_manifest():
    if not sm.MODEL.exists():
        pytest.skip("models/shadow_meta_v1.joblib not frozen")
    man = json.loads(sm.MANIFEST.read_text())
    art = sm.load_model()
    assert man["features"] == art["features"] == sm.FEATURES and man["version"] == art["version"] == "shadow_meta_v1"
    assert set(art["groups"]) == {"momentum_trend", "mean_reversion"} and art["groups"]["mean_reversion"]["low_sample"]
    assert sm.score("gotobi_postfix_short", dict.fromkeys(sm.FEATURES, 0.0)) is None
