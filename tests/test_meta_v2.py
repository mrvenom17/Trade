"""v2 ablation machinery: the 10 added features are causal and sign-aligned, CPCV purges around every test block,
risk-neutral sizes average 1.00x on the calibration fold, and PBO / DSR behave on known cases."""
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

lab = pytest.importorskip("meta_label_lab")


def walk(seed, px, n_days=40):
    rng = np.random.default_rng(seed)
    t0 = int(datetime(2026, 11, 20, tzinfo=UTC).timestamp())
    ts = np.arange(t0, t0 + n_days * 86400, 60)
    ts = ts[np.array([datetime.fromtimestamp(x, UTC).weekday() < 5 for x in ts])]
    c = px * np.exp(np.cumsum(rng.normal(0, 2e-4, len(ts))))
    o = np.r_[c[0], c[:-1]]
    return {"ts": ts, "bid_o": o, "bid_c": c, "bid_h": np.maximum(o, c) * (1 + 1e-4), "bid_l": np.minimum(o, c) * (1 - 1e-4)}


@pytest.fixture(scope="module")
def mkt():
    B = {s: walk(i, px) for i, (s, px) in enumerate(zip(lab.SYMS4, (2000.0, 1.08, 21000.0, 157.0)))}
    return B, {s: lab.h1_table(b) for s, b in B.items()}, {s: lab.day_table(b) for s, b in B.items()}


def test_v2_features_are_causal(mkt):
    B, H1, D = mkt
    t = int(datetime(2026, 12, 23, 15, 0, tzinfo=UTC).timestamp())
    x = lab.v2_features("EURUSD", -1, t, B, H1, D)
    assert all(np.isfinite(v) for v in x.values()), x
    B2 = {s: {k: v.copy() for k, v in b.items()} for s, b in B.items()}
    for b in B2.values():                                                  # every bar opening at t or later changed
        j = np.searchsorted(b["ts"], t - 60, side="right")
        for k in ("bid_o", "bid_h", "bid_l", "bid_c"):
            b[k][j:] *= 1.05
    H2, D2 = {s: lab.h1_table(b) for s, b in B2.items()}, {s: lab.day_table(b) for s, b in B2.items()}
    assert lab.v2_features("EURUSD", -1, t, B2, H2, D2) == pytest.approx(x)


def test_v2_sign_alignment(mkt):
    B, H1, D = mkt
    t = int(datetime(2026, 12, 23, 15, 0, tzinfo=UTC).timestamp())
    a, b = lab.v2_features("USDJPY", 1, t, B, H1, D), lab.v2_features("USDJPY", -1, t, B, H1, D)
    for k in ("usd_impulse_1h", "usd_impulse_4h", "nas_risk_sentiment_4h", "overnight_gap_atr"):
        assert b[k] == pytest.approx(-a[k])
    for k in ("cross_market_vol_sync", "prev_day_range_atr", "intraday_range_used_atr", "is_monday", "is_friday",
              "is_month_end_window"):
        assert b[k] == pytest.approx(a[k])
    eur = lab.v2_features("EURUSD", 1, t, B, H1, D)                          # a EURUSD long is short USD
    assert eur["usd_impulse_1h"] == pytest.approx(-a["usd_impulse_1h"])
    assert lab.month_end_window(datetime(2026, 12, 29).date()) and not lab.month_end_window(datetime(2026, 12, 24).date())


def test_cpcv_15_splits_purged_and_embargoed():
    rng = np.random.default_rng(0)
    s = np.sort(rng.integers(1_577_836_800, 1_798_675_200, 2000))
    df = pd.DataFrame({"event_start": s, "event_end": s + rng.integers(600, 2 * 86400, 2000)})
    edges, combos = lab.cpcv_splits(df["event_start"].to_numpy())
    assert len(combos) == 15
    for tb in combos:
        train, test = lab.cpcv_train_test(df, edges, tb)
        assert len(train) + len(test) <= len(df) and not set(train.index) & set(test.index)
        blk = np.searchsorted(edges, test["event_start"], side="right") - 1
        for b in tb:
            t = test[blk == b]
            a, z = t["event_start"].min(), t["event_end"].max()
            near = train[(train["event_end"] >= a - lab.EMBARGO) & (train["event_start"] <= z + lab.EMBARGO)]
            assert near.empty


def test_risk_neutral_sizes_average_one_on_the_calibration_fold():
    rng = np.random.default_rng(1)
    n = 900
    df = pd.DataFrame({f: rng.normal(size=n) for f in lab.SETS["v1_base"]})
    df["label"] = (df["trend_efficiency"] + rng.normal(size=n) > 0).astype(int)
    df["net_pnl_r"] = np.where(df["label"] == 1, 1.0, -1.0)
    df["strategy_id"] = "x"
    fit, val, cal = df.iloc[:600], df.iloc[600:750], df.iloc[750:]
    g = lab.fit_v2(fit, val, cal, [], lab.SETS["v1_base"], False)
    sc = lab.scores2(g, cal)
    for p in lab.POLICIES:
        w = lab.size2(p, sc, g)
        if p.startswith("risk_neutral"):
            assert w.mean() == pytest.approx(1.0)
            assert 0.6 < w.min() and w.max() < 1.45
        else:
            assert set(np.unique(w)) <= {0.5, 1.0}


def test_pbo_and_dsr_on_known_cases():
    rows = []
    rng = np.random.default_rng(2)
    for sp in range(15):
        for cfg in range(10):
            skill = cfg / 10                                                   # config 9 is best IS and OOS
            for seg in ("IS", "OOS"):
                rows.append({"set": "s", "group": "g", "split": sp, "seg": seg, "policy": str(cfg),
                             "d_exp": skill + rng.normal(0, 0.01)})
    assert lab.pbo(pd.DataFrame(rows), "g") == 0.0
    noise = pd.DataFrame(rows).assign(d_exp=rng.normal(size=len(rows)))
    assert 0.2 < lab.pbo(noise, "g") < 0.8
    srs = rng.normal(0, 0.02, 84)
    assert lab.dsr(rng.normal(0, 1, 1250), srs) < 0.95                          # noise after 84 trials
    assert lab.dsr(rng.normal(0.2, 1, 1250), srs) > 0.95                        # a real 0.2 SR/day edge
