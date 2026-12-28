"""pairs_trading_screen: causal rolling beta / z, ADF gate toggle, both-leg spread costs, zero look-ahead."""
from datetime import UTC, datetime

import numpy as np
import pytest

import pairs_trading_screen as pt

T0 = int(datetime(2023, 3, 6, tzinfo=UTC).timestamp())          # a Monday


def legs(n=12_000, seed=3, sa=0.02, sb=0.01, cointegrated=True):
    """Aligned M1 dicts for legs XXX / YYY (no commission model): ln A = 1.3 ln B + OU noise, constant spreads."""
    rng = np.random.default_rng(seed)
    lb = np.log(50) + np.cumsum(rng.normal(0, 4e-4, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.995 * ou[i - 1] + rng.normal(0, 3e-4)
    la = 1.3 * lb + (ou if cointegrated else np.cumsum(rng.normal(0, 4e-4, n))) + np.log(100 / 50 ** 1.3)
    ts = T0 + np.arange(n, dtype=np.int64) * 60
    out = []
    for lp, s in ((la, sa), (lb, sb)):
        mid = np.exp(lp)
        d = {"ts": ts, "volume": np.ones(n)}
        for x in "ohlc":
            d[f"bid_{x}"], d[f"ask_{x}"] = mid - s / 2, mid + s / 2
        d["bid_h"], d["ask_h"] = d["bid_h"] + s / 4, d["ask_h"] + s / 4
        d["bid_l"], d["ask_l"] = d["bid_l"] - s / 4, d["ask_l"] - s / 4
        out.append(d)
    return out


P = {**pt.DEFAULTS, "timeframe": "5m", "lookback_bars": 60, "use_adf": False, "weekend_flat": False}


def test_rolling_beta_and_z_are_causal_ols_of_the_trailing_window():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 1, 300))
    y = 0.7 * x + rng.normal(0, 1, 300)
    beta, z, sd, adf = pt.rolling(y, x, 50)
    i = 200
    ys, xs = y[i - 49:i + 1], x[i - 49:i + 1]
    b = np.polyfit(xs, ys, 1)
    e = ys - np.polyval(b, xs)
    assert beta[i] == pytest.approx(b[0])
    assert z[i] == pytest.approx(e[-1] / e.std(ddof=1))
    assert np.isnan(beta[:49]).all() and np.isfinite(beta[49:]).all()
    y2 = y.copy()
    y2[i + 1:] += 100                                               # the future changes, the past does not
    b2, z2, _, a2 = pt.rolling(y2, x, 50)
    np.testing.assert_array_equal(z[:i + 1], z2[:i + 1])
    np.testing.assert_array_equal(adf[:i + 1], a2[:i + 1])


def test_adf_gate_toggle_blocks_entries_when_the_spread_is_not_stationary():
    n = 400
    z = np.where(np.arange(n) % 40 == 10, 2.5, 0.0)                # an entry signal every 40 bars, revert next bar
    args = (np.arange(n), np.zeros(n, int), np.full(n, 600), np.ones(n), z, np.ones(n))
    off = pt.signals(*args, np.full(n, -10.0), np.ones(n, bool), {**P, "use_adf": False})
    fail = pt.signals(*args, np.full(n, 0.0), np.ones(n, bool), {**P, "use_adf": True})       # t 0 > crit: not stationary
    ok = pt.signals(*args, np.full(n, -10.0), np.ones(n, bool), {**P, "use_adf": True})
    assert len(off) == len(ok) > 5 and fail == []
    assert pt.adf_crit(0.01, 96) < pt.adf_crit(0.05, 96) < pt.adf_crit(0.10, 96) < -2.9


def test_both_legs_pay_their_spread_on_entry_and_exit():
    a, b = legs()
    df = pt.simulate("XXX", "YYY", a, b, P)["trades"]
    assert len(df) > 10
    cost = (df["r_gross"] - df["r"]) * df["R"]                       # return units per $1 of leg A
    want = 0.02 / ((df["entry"] + df["exit"]) / 2) + df["notional_b"] * 0.01 / ((df["entry_b"] + df["exit_b"]) / 2)
    np.testing.assert_allclose(cost, want, rtol=0.03)
    assert (df["mae_a_r"] > 0).any() and (df["mae_b_r"] > 0).any()
    assert (df["mae_r"] <= df["mae_a_r"] + df["mae_b_r"] + 1e-12).all()


def test_no_look_ahead_trades_before_a_cut_do_not_change_when_the_future_does():
    a, b = legs()
    base = pt.simulate("XXX", "YYY", a, b, P)["trades"]
    cut = a["ts"][8000]
    a2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    for k in ("bid_o", "bid_h", "bid_l", "bid_c", "ask_o", "ask_h", "ask_l", "ask_c"):
        a2[k][8000:] *= 1.05                                            # a regime break after the cut
    alt = pt.simulate("XXX", "YYY", a2, b, P)["trades"]
    done = lambda d: d[d["t_out"] < cut - 3600].reset_index(drop=True)  # noqa: E731
    assert len(done(base)) > 5
    np.testing.assert_allclose(done(base)[["t_in", "t_out", "side", "r"]].to_numpy(dtype=float),
                               done(alt)[["t_in", "t_out", "side", "r"]].to_numpy(dtype=float))


def test_registry_marks_missing_pairs_waiting_and_bad_params_are_refused():
    st = {r["pair"]: r for r in pt.status()}
    assert set(st) == {f"{a}/{b}" for a, b in pt.PAIRS}
    assert st["XAUUSD/XAGUSD"]["status"] in ("WAITING DATA", "READY")
    with pytest.raises(ValueError):
        pt.run("XAUUSD", "EURUSD", {"entry_z": 4.0, "stop_z": 3.5}, export=False)
    with pytest.raises(ValueError):
        pt.run("XAUUSD", "EURUSD", {"made_up": 1}, export=False)
    assert pt.key_of("XAUUSD", "EURUSD", pt.DEFAULTS) == "pairs__xauusd_eurusd"
