import numpy as np

from nas100_noise_area_stop import stopped


def test_hard_stop_fills_at_stop_or_gapped_open_on_the_right_side():
    ts = np.array([0, 60, 120, 180])
    col = {"bid_l": np.array([99.8, 98.0, 99.0, 99.0]), "bid_o": np.array([99.9, 98.2, 99.0, 99.0]),
           "ask_h": np.array([100.1, 100.2, 101.6, 100.0]), "ask_o": np.array([100.0, 100.1, 101.5, 100.0])}
    f = {"s": np.array([1, -1]), "ai": np.array([100.0, 100.0]), "bi": np.array([99.9, 99.9]),
         "ao": np.array([100.1, 100.1]), "bo": np.array([100.0, 100.0]), "R": np.array([1.0, 1.0]),
         "t_in": np.array([0, 0]), "t_out": np.array([180, 180])}
    r, hit = stopped(f, ts, col, np.inf)                       # no stop: the normal exit
    assert not hit.any() and np.allclose(r, [0.0, -0.2])
    r, hit = stopped(f, ts, col, 1.5)
    assert hit.tolist() == [True, True]
    assert np.isclose(r[0], 98.2 - 100.0)                      # long: gapped through 98.5 -> bar open 98.2
    assert np.isclose(r[1], 99.9 - 101.5)                      # short: stop 101.4, bar opened 101.5
    r, hit = stopped(f, ts, col, 2.5)                          # never touched
    assert not hit.any()
