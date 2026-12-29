"""Live signals of the locked five-market ATR rules and Noise-Area, for the manual-execution co-pilot.

Same definitions as research/five_market_atr_screen.py (#1, #2 momentum, #4 fade) and
msle.strategies.noise_area (band+VWAP L/S), with their numbers taken from config/strategies.json:
  momentum (#1 xau_ny_mom, #2 nas100_open_mom)
      move = mid open of the M1 bar at entry_window_et[0] - mid open of the bar at ref_time_et; |move| >
      trigger_atr_mult x ATR -> market in its direction at that bar; stop stop_atr_mult x ATR; exit exit_time_et.
  fade (#4 eurusd_fade_short, short only)
      ref = last mid close before ref_time_et; first 15M close in entry_window_et above ref + trigger x ATR ->
      sell at the next 15M open (below ref - trigger x ATR first cancels the day); stop stop x ATR; exit.
  lon_trend (#7 usdjpy_lon_trend_mom)
      ref = prior NY day mid close; trend up if ref > SMA of the 10 completed daily closes ending at ref, else down;
      first 15M close in entry_window_et beyond ref +/- trigger x ATR: market at the next 15M open if that side is
      the trend's, else no trade today; stop stop x ATR; exit exit_time_et.
  gotobi (gotobi_postfix_short, research/usdjpy_gotobi_screen.py)
      on a Gotobi day (msle.strategies.gotobi) sell at the 09:55 JST (00:55 UTC) M1 bar open (bid), visible stop
      GOTOBI_STOP_PIPS (20) above the fill, exit 10:20 JST (01:20 UTC); act within 5 min. Japan has no DST, so
      these are fixed UTC times; the ET fields are not used.
  noise_area   position after each 30-min decision (10:00..15:30 ET); 1R = 14-session daily std x price,
               catastrophe stop catastrophe_stop_r x 1R, flat at exit_time_et.
Times are ET; a time at or after 17:00 belongs to the evening before the NY day (the day starts 17:00 ET).
ATR(atr_period): mean daily true range (mid, 17:00-17:00 NY days) of the completed days before today.
bars: M1 dict ts (bar open, epoch s), bid_o/h/l/c, ask_o/h/l/c, volume; at least atr_period + 2 NY days.
A signal is a plain dict; no broker access here (tests/test_strategy_isolation.py).
"""
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from msle.features import NY, trading_day_ids
from msle.strategies.gotobi import gotobi_day
from msle.strategies.noise_area import DECISIONS, Params, levels, positions, session_grid

KIND = {"xau_ny_mom": "momentum", "nas100_open_mom": "momentum", "eurusd_fade_short": "fade",
        "usdjpy_lon_trend_mom": "lon_trend", "gotobi_postfix_short": "gotobi", "noise_area": "noise_area"}
GOTOBI_STOP_PIPS = 20.0                                   # hard: the visible broker stop the research tested
GOTOBI_UTC = ((0, 55), (1, 0), (1, 20))                   # entry bar open, act by, exit (09:55 / 10:00 / 10:20 JST)
TOKYO = ZoneInfo("Asia/Tokyo")


def morning(day_id) -> date:
    return date(1970, 1, 1) + timedelta(days=int(day_id) + 1)


def et_on(day_id, hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    d = morning(day_id) - timedelta(days=1 if h >= 17 else 0)
    return int(datetime.combine(d, time(h, m), NY).timestamp())


def mid(b, x):
    return (b[f"bid_{x}"] + b[f"ask_{x}"]) / 2


def atr_today(b, day, n) -> float:
    ids = trading_day_ids(b["ts"])
    h, low, c = mid(b, "h"), mid(b, "l"), mid(b, "c")
    days = np.unique(ids[ids < day])[-(n + 1):]
    if len(days) < n + 1:
        return float("nan")
    hi = np.array([h[ids == d].max() for d in days])
    lo = np.array([low[ids == d].min() for d in days])
    cl = np.array([c[ids == d][-1] for d in days])
    tr = np.maximum(hi[1:], cl[:-1]) - np.minimum(lo[1:], cl[:-1])
    return float(tr.mean())


def at(ts, t, tol=300) -> int:
    j = int(np.searchsorted(ts, t))
    return j if j < len(ts) and ts[j] - t <= tol else -1


def _signal(name, p, b, j, side, stop_dist, day, **extra) -> dict:
    fill = float(b["ask_o"][j] if side > 0 else b["bid_o"][j])
    ex, win = p.get("exit_time_et"), p.get("entry_window_et")
    return {"strategy": name, "symbol": p["symbol"], "side": int(side), "t_signal": int(b["ts"][j]),
            "entry": fill, "stop": fill - side * stop_dist, "stop_dist": float(stop_dist),
            "exit_utc": et_on(day, ex) if ex else None, "act_by_utc": et_on(day, win[1]) if win else None,
            "day": int(day), "action": "enter", **extra}


def momentum(name, p, b, now) -> dict | None:
    day = int(trading_day_ids([now])[0])
    t_chk = et_on(day, p["entry_window_et"][0])
    if now < t_chk:
        return None
    jr, jc = at(b["ts"], et_on(day, p["ref_time_et"])), at(b["ts"], t_chk)
    atr = atr_today(b, day, p["atr_period"])
    if jr < 0 or jc < 0 or not np.isfinite(atr):
        return None
    move = mid(b, "o")[jc] - mid(b, "o")[jr]
    if abs(move) <= p["trigger_atr_mult"] * atr:
        return None
    return _signal(name, p, b, jc, 1 if move > 0 else -1, p["stop_atr_mult"] * atr, day, atr=atr, move=float(move))


def fade(name, p, b, now) -> dict | None:
    day = int(trading_day_ids([now])[0])
    ts, c = b["ts"], mid(b, "c")
    jref = int(np.searchsorted(ts, et_on(day, p["ref_time_et"]))) - 1
    atr = atr_today(b, day, p["atr_period"])
    if jref < 0 or not np.isfinite(atr):
        return None
    ref = c[jref]
    t0, t1 = et_on(day, p["entry_window_et"][0]), et_on(day, p["entry_window_et"][1])
    for s in range(t0, t1, 900):
        if s + 900 > now:                                         # bar not closed yet
            return None
        k = int(np.searchsorted(ts, s + 900)) - 1
        if k < 0 or ts[k] < s:
            continue                                              # empty 15M bar
        if c[k] < ref - p["trigger_atr_mult"] * atr:
            return None                                           # moved down first: no fade today
        if c[k] > ref + p["trigger_atr_mult"] * atr:
            j = at(ts, s + 900)
            if j < 0 or now < ts[j]:
                return None
            return _signal(name, p, b, j, -1, p["stop_atr_mult"] * atr, day, atr=atr, ref=float(ref))
    return None


def lon_trend(name, p, b, now) -> dict | None:
    day = int(trading_day_ids([now])[0])
    ts, c = b["ts"], mid(b, "c")
    ids = trading_day_ids(ts)
    prev = np.unique(ids[ids < day])[-10:]
    atr = atr_today(b, day, p["atr_period"])
    if len(prev) < 10 or not np.isfinite(atr):
        return None
    dc = np.array([c[ids == d][-1] for d in prev])
    ref, trend = dc[-1], 1 if dc[-1] > dc.mean() else -1
    t0, t1 = et_on(day, p["entry_window_et"][0]), et_on(day, p["entry_window_et"][1])
    for s in range(t0, t1, 900):
        if s + 900 > now:
            return None
        k = int(np.searchsorted(ts, s + 900)) - 1
        if k < 0 or ts[k] < s:
            continue
        side = 1 if c[k] > ref + p["trigger_atr_mult"] * atr else -1 if c[k] < ref - p["trigger_atr_mult"] * atr else 0
        if side == 0:
            continue
        if side != trend:
            return None                                           # first move against the daily trend: no trade
        j = at(ts, s + 900)
        if j < 0 or now < ts[j]:
            return None
        return _signal(name, p, b, j, side, p["stop_atr_mult"] * atr, day, atr=atr, ref=float(ref), trend=trend)
    return None


def gotobi(name, p, b, now) -> dict | None:
    d = datetime.fromtimestamp(now, TOKYO).date()
    (eh, em), (ah, am), (xh, xm) = GOTOBI_UTC
    t_in = int(datetime(d.year, d.month, d.day, eh, em, tzinfo=UTC).timestamp())
    if now < t_in or not gotobi_day(d):
        return None
    j = at(b["ts"], t_in)
    if j < 0 or b["ts"][j] != t_in:
        return None                                               # no 09:55 JST bar: no fix trade
    pip = 10 * p["point"]
    utc = lambda h, m: int(datetime(d.year, d.month, d.day, h, m, tzinfo=UTC).timestamp())  # noqa: E731
    return {**_signal(name, p, b, j, -1, GOTOBI_STOP_PIPS * pip, int(trading_day_ids([now])[0]), gotobi_date=str(d)),
            "exit_utc": utc(xh, xm), "act_by_utc": utc(ah, am)}


def noise_area(name, p, b, now) -> dict | None:
    """The action due at the latest 30-min decision whose bar has closed (enter / flip / exit), or None."""
    g = session_grid({"ts": b["ts"], **{x: mid(b, x) for x in "ohlc"}, "volume": b.get("volume", np.ones(len(b["ts"])))},
                     1, partial_last=True)
    if not len(g["day"]):
        return None
    local = datetime.fromtimestamp(now, UTC).astimezone(NY)
    if g["date"][-1] != local.date():
        return None
    mins = local.hour * 60 + local.minute
    js = [k for k, d in enumerate(DECISIONS) if d <= mins]
    if not js:
        return None
    pr = Params(vwap_entry=True)
    lv = levels(g, pr)
    pos = positions(lv, pr)[-1]
    j = js[-1]
    prev = int(pos[j - 1]) if j else 0
    cur = int(pos[j])
    if cur == prev or not np.isfinite(lv["vol"][-1]):
        return None
    t_dec = int(datetime.combine(local.date(), time(*divmod(DECISIONS[j], 60)), NY).timestamp())
    k = at(b["ts"], t_dec)
    if k < 0:
        return None
    day = int(trading_day_ids([now])[0])
    R = float(lv["vol"][-1] * lv["price"][-1, j])
    act = "enter" if prev == 0 else "exit" if cur == 0 else "flip"
    if cur == 0:
        x = float(b["bid_o"][k] if prev > 0 else b["ask_o"][k])
        return {"strategy": name, "symbol": p["symbol"], "side": -prev, "t_signal": int(b["ts"][k]), "entry": x,
                "stop": None, "stop_dist": None, "exit_utc": None, "act_by_utc": t_dec + 300, "day": day,
                "action": "exit", "R": R}
    return {**_signal(name, p, b, k, cur, p["catastrophe_stop_r"] * R, day, R=R, action=act), "act_by_utc": t_dec + 300}


def signal(name, p, b, now) -> dict | None:
    fn = {"momentum": momentum, "fade": fade, "lon_trend": lon_trend, "gotobi": gotobi, "noise_area": noise_area}.get(KIND.get(name, ""))
    return fn(name, p, b, int(now)) if fn else None
