import pytest

from conftest import WIN, at
from msle import broker as m


def _armed(rig):
    now = at(WIN, "09:00")
    rig.warm(now)
    return now


def test_bracket_is_server_side(rig):
    now = _armed(rig)
    _, fill = rig.gk.submit(rig.intent(now, side=-1, sl=2.0, tp=3.0), now)
    p = rig.mt5.positions[fill.ticket]
    assert p.sl == pytest.approx(2652.0) and p.tp == pytest.approx(2647.0)     # sold at bid 2650.00
    assert rig.mt5.sent[-1]["magic"] == rig.risk.magic


def test_slippage_is_recorded(rig):
    now = _armed(rig)
    rig.mt5.slippage = 0.15
    _, fill = rig.gk.submit(rig.intent(now), now)
    assert fill.slippage == pytest.approx(0.15)
    assert rig.events("fill")[-1]["slippage"] == pytest.approx(0.15)


def test_requote_is_retried(rig):
    now = _armed(rig)
    rig.mt5.fail_retcodes.extend([m.TRADE_RETCODE_REQUOTE])
    _, fill = rig.gk.submit(rig.intent(now), now)
    assert fill and len(rig.mt5.positions) == 1 and len(rig.mt5.sent) == 2


def test_lost_reply_does_not_double_the_position(rig):
    now = _armed(rig)
    rig.mt5.lose_replies = 1                                  # executed, but the reply never arrives
    _, fill = rig.gk.submit(rig.intent(now), now)
    assert fill and len(rig.mt5.positions) == 1 and len(rig.mt5.sent) == 1


def test_duplicate_intent_id_is_refused(rig):
    now = _armed(rig)
    it = rig.intent(now, id="dup-1")
    assert rig.ex.send(it, 1.0, now)
    assert rig.ex.send(it, 1.0, now) is None
    assert len(rig.mt5.positions) == 1


def test_hard_reject_gives_up(rig):
    now = _armed(rig)
    rig.mt5.fail_retcodes.extend([m.TRADE_RETCODE_NO_MONEY])
    d, fill = rig.gk.submit(rig.intent(now), now)
    assert d.approved and fill is None and not rig.mt5.positions
    assert "10019" in rig.events("exec_error")[-1]["reason"]
