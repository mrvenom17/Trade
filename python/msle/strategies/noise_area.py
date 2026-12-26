"""Noise-Area intraday momentum (Zarattini, Aziz & Barbon 2024), shared by research and the live engine.

Regular session 09:30-16:00 America/New_York (DST-aware per bar). Only full NYSE sessions count: holidays and
early closes (13:00 ET) are skipped, and overnight bars never enter the open, the VWAP or the bands.

  price at T     close of the bar that ends at T (bars are labelled by open time)
  move           |price(d, T) / open(d, 09:30) - 1|
  sigma(d, T)    mean of move over the `lookback` previous full sessions (day d itself never)
  Upper / Lower  max / min(open(d), close(d-1, 16:00)) x (1 +/- sigma(d, T))
  decisions      10:00, 10:30, ..., 15:30 ET; flat at 16:00 ET
  long exit      price < max(Upper, VWAP); short exit price > min(Lower, VWAP)   (checked first)
  entry          long price > Upper (vwap_entry: > max(Upper, VWAP)), short mirror; long_only drops shorts
A position exit and an opposite entry can happen at the same decision (a flip).
Sizing (paper): leverage = min(max_leverage, target_vol / std of the previous `vol_days` daily
close-to-close returns). The research runner also uses that daily std x price as 1R.

Live: `NoiseArea.on_bar` emits an entry intent when the target position turns non-zero (catastrophic stop
= 1 daily std; the session config config/session_nas100.json flattens at 16:00 ET). Signal exits need an
engine exit hook that does not exist yet: `target()` returns the position the engine should hold.
"""
from dataclasses import dataclass
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import numpy as np
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday,
                                    sunday_to_monday)

from msle.models import OrderIntent
from msle.strategies.displacement import _local

NY = ZoneInfo("America/New_York")
OPEN, CLOSE = 9 * 60 + 30, 16 * 60
DECISIONS = tuple(range(10 * 60, CLOSE, 30))                    # 10:00 .. 15:30


@dataclass(frozen=True)
class Params:
    lookback: int = 14
    vwap_entry: bool = False
    long_only: bool = False
    target_vol: float = 0.02
    max_leverage: float = 4.0
    vol_days: int = 14


class _NYSE(AbstractHolidayCalendar):
    rules = [Holiday("NewYear", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay, Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01",
                                                observance=nearest_workday),
             Holiday("July4", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


def nyse_closed(y0: int, y1: int) -> tuple[set[date], set[date]]:
    """(full holidays, 13:00 early closes) for years y0..y1. ponytail: rule-based; one-off closures
    (e.g. national days of mourning) are not listed."""
    hol = {d.date() for d in _NYSE().holidays(f"{y0}-01-01", f"{y1}-12-31")}
    early = set()
    for y in range(y0, y1 + 1):
        tg = next(d.date() for d in USThanksgivingDay.dates(f"{y}-01-01", f"{y}-12-31"))
        early.add(date.fromordinal(tg.toordinal() + 1))
        for d in (date(y, 7, 3), date(y, 12, 24)):
            if d.weekday() < 5 and d not in hol:
                early.add(d)
    return hol, early


def session_grid(b: dict, tf: int = 1, tz: ZoneInfo = NY, partial_last: bool = False) -> dict:
    """Full regular sessions as (days x cols) arrays, col k = the bar opening at 09:30 + k*tf (the last col
    opens at 16:00 and is used only for its open). b: ts (bar open, epoch s), o, h, l, c, volume.
    partial_last keeps the last session even if incomplete (live: the session in progress)."""
    if 30 % tf:
        raise ValueError("bar size must divide 30 minutes")
    ts = np.asarray(b["ts"], dtype=np.int64)
    day, minute = _local(ts, tz)
    ncol = (CLOSE - OPEN) // tf + 1
    inside = (minute >= OPEN) & (minute <= CLOSE) & ((minute - OPEN) % tf == 0)
    days = np.unique(day[inside])
    if not len(days):
        return {"day": days, "date": [], **{k: np.zeros((0, ncol)) for k in "ohlcv"}, "tf": tf}
    dates = [date.fromordinal(date(1970, 1, 1).toordinal() + int(d)) for d in days]
    hol, early = nyse_closed(dates[0].year, dates[-1].year)
    keep = np.array([d.weekday() < 5 and d not in hol and d not in early for d in dates])
    days, dates = days[keep], [d for d, k in zip(dates, keep) if k]
    row = np.searchsorted(days, day)
    ok = inside & (row < len(days)) & (days[np.minimum(row, len(days) - 1)] == day)
    g = {k: np.full((len(days), ncol), np.nan) for k in "ohlcv"}
    r, col = row[ok], (minute[ok] - OPEN) // tf
    for k, src in zip("ohlcv", ("o", "h", "l", "c", "volume")):
        g[k][r, col] = np.asarray(b[src], dtype=np.float64)[ok]
    body = np.isfinite(g["c"][:, :-1])
    full = np.isfinite(g["o"][:, 0]) & (body.sum(1) >= 0.95 * (ncol - 1))
    if partial_last and len(full):
        full[-1] = np.isfinite(g["o"][-1, 0])
    g = {k: v[full] for k, v in g.items()}
    days, dates = days[full], [d for d, f in zip(dates, full) if f]
    c = g["c"][:, :-1]                                           # forward-fill gaps inside the session
    idx = np.where(np.isfinite(c), np.arange(c.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    c = np.take_along_axis(c, idx, axis=1)
    c[:, 0] = np.where(np.isfinite(c[:, 0]), c[:, 0], g["o"][:, 0])
    g["c"][:, :-1] = np.where(np.isfinite(c), c, g["o"][:, :1])
    return {"day": days, "date": dates, **g, "tf": tf}


def levels(g: dict, p: Params) -> dict:
    """Per day and decision: price, Upper, Lower, VWAP; plus open, 16:00 close, daily vol and leverage."""
    tf = g["tf"]
    cols = np.array([(t - OPEN) // tf - 1 for t in DECISIONS])   # bar ending at each decision time
    o0, c = g["o"][:, 0], g["c"][:, :-1]
    close16 = c[:, -1]
    n = len(o0)
    move = np.abs(c[:, cols] / o0[:, None] - 1)
    sigma = np.full_like(move, np.nan)
    for d in range(p.lookback, n):
        sigma[d] = move[d - p.lookback:d].mean(0)
    prev = np.r_[np.nan, close16[:-1]]
    hi_ref, lo_ref = np.fmax(o0, prev), np.fmin(o0, prev)
    hi_ref[0] = lo_ref[0] = np.nan
    tp = (g["h"][:, :-1] + g["l"][:, :-1] + c) / 3
    v = np.nan_to_num(g["v"][:, :-1])
    tp_f = np.where(np.isfinite(tp), tp, c)
    cv, cpv = np.cumsum(v, 1), np.cumsum(tp_f * v, 1)
    eq = np.cumsum(tp_f, 1) / np.arange(1, c.shape[1] + 1)
    vwap = np.where(cv > 0, cpv / np.where(cv > 0, cv, 1), eq)[:, cols]
    ret = np.r_[np.nan, close16[1:] / close16[:-1] - 1]
    vol = np.full(n, np.nan)
    for d in range(p.vol_days + 1, n):
        vol[d] = np.std(ret[d - p.vol_days:d], ddof=1)
    with np.errstate(divide="ignore"):
        lev = np.minimum(p.max_leverage, p.target_vol / vol)
    return {"price": c[:, cols], "upper": hi_ref[:, None] * (1 + sigma), "lower": lo_ref[:, None] * (1 - sigma),
            "vwap": vwap, "sigma": sigma, "open": o0, "close16": close16, "vol": vol,
            "leverage": lev, "cols": cols}


def positions(lv: dict, p: Params) -> np.ndarray:
    """Target position (+1 / 0 / -1) after each decision, per day. NaN levels (warm-up) -> flat."""
    px, up, lo, vw = lv["price"], lv["upper"], lv["lower"], lv["vwap"]
    pos = np.zeros(px.shape, dtype=np.int8)
    cur = np.zeros(px.shape[0], dtype=np.int8)
    for j in range(px.shape[1]):
        long_stop, short_stop = np.fmax(up[:, j], vw[:, j]), np.fmin(lo[:, j], vw[:, j])
        cur = np.where((cur > 0) & ~(px[:, j] >= long_stop), 0, cur)
        cur = np.where((cur < 0) & ~(px[:, j] <= short_stop), 0, cur)
        go_long = px[:, j] > (long_stop if p.vwap_entry else up[:, j])
        go_short = px[:, j] < (short_stop if p.vwap_entry else lo[:, j])
        if p.long_only:
            go_short[:] = False
        cur = np.where(cur == 0, np.where(go_long, 1, np.where(go_short, -1, 0)), cur).astype(np.int8)
        pos[:, j] = cur
    return pos


def trades(pos: np.ndarray) -> np.ndarray:
    """Rows (day, entry decision j, exit decision j or len(DECISIONS) = 16:00, side)."""
    n = pos.shape[1]
    out = []
    for d in np.flatnonzero((pos != 0).any(1)):
        side, j0 = 0, 0
        for j in range(n + 1):
            s = pos[d, j] if j < n else 0
            if s != side:
                if side:
                    out.append((d, j0, j, side))
                side, j0 = s, j
    return np.array(out, dtype=np.int64).reshape(-1, 4)


class NoiseArea:
    """Live adapter (engine Strategy protocol). Bars: mid OHLC + volume, any size dividing 30 minutes."""

    def __init__(self, params: Params = Params(), tf: int = 5, name: str = "noise_area"):
        self.p, self.tf, self.name = params, tf, name
        self._last: tuple | None = None

    def target(self, bars: dict, now: datetime) -> int | None:
        """Position to hold after the decision whose bar just closed, or None if no decision is due."""
        out = self._decide(bars, now)
        return None if out is None else out[0]

    def _decide(self, bars, now):
        if not len(bars["ts"]):
            return None
        end = int(bars["ts"][-1]) + self.tf * 60
        local = datetime.fromtimestamp(end, UTC).astimezone(NY)
        if local.hour * 60 + local.minute not in DECISIONS or now.timestamp() < end:
            return None
        g = session_grid(bars, self.tf, partial_last=True)
        if not len(g["day"]) or g["date"][-1] != local.date():
            return None
        lv = levels(g, self.p)
        j = DECISIONS.index(local.hour * 60 + local.minute)
        return int(positions(lv, self.p)[-1, j]), lv, j

    def on_bar(self, bars: dict, now: datetime) -> OrderIntent | None:
        out = self._decide(bars, now)
        if out is None:
            return None
        pos, lv, j = out
        prev = self._last[0] if self._last and self._last[1] == lv["open"][-1] else 0
        self._last = (pos, lv["open"][-1])
        if pos == 0 or pos == prev or not np.isfinite(lv["vol"][-1]):
            return None
        px = float(lv["price"][-1, j])
        risk = float(lv["vol"][-1] * px)                          # 1 daily std: catastrophic stop, 1R
        return OrderIntent(f"{self.name}-{int(bars['ts'][-1])}", now, pos, risk, 10 * risk, risk, px, None, self.name)
