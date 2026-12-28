"""Top-down structure + Golden Pocket playbook as a deterministic, causal, non-repainting rule engine, 2020-2024.

    PYTHONPATH=python:research python research/topdown_structure_gp.py [--symbol XAUUSD] [--grid] [--no-export]
        [--set key=value ...]        (any DEFAULTS key, e.g. --set pip_size=1.0 --set entry_mode=5m_close)

Bars are built from M1 mid (bid+ask)/2 on New York time, days starting 17:00 ET (1D, 4H from 17:00, 1H, 30m/15m,
5m). A bar is known only at its bucket end. Every rule reads closed bars only.
1. Swings: a high at bar j is a swing high if it is above the k bars before and >= the k bars after
   (k = swing_lookback); it is confirmed (exists) only at the close of bar j+k. Same for lows. Never repaints.
2. 1D and 4H bias: on each new confirmed swing, the last two highs / lows give HH+HL = BULL, LH+LL = BEAR, mixed
   (e.g. LH then HL) = NEUTRAL with a No-Trade Box [last swing low, last swing high]. NEUTRAL blocks entries until
   `box_confirm_closes` consecutive 4H closes sit outside the box (then BULL above / BEAR below). A close beyond the
   last opposite swing (BOS) flips BULL <-> BEAR. Trades need 4H bias (and the same 1D bias if require_daily_agree).
3. 1H levels: confirmed 1H swings (major: h1_swing_lookback bars each side). A level is broken at the first 1H close beyond it; with a displacement body
   >= disp_atr_mult x ATR14(1H) it flips (broken resistance -> support, and vice versa). The opposing zone for a
   long is the nearest unbroken swing high or flipped support->resistance above; when two lie within
   zone_merge_atr x ATR, the more recent wins. Zones are +-zone_pad_atr x ATR wide.
4. Sweep (sweep_tf 15m / 30m, entry window only): a bar trades through the day's Asia (18:00-02:00 ET, usable from
   02:00) or London (02:00-08:00 ET, usable from 08:00) low and closes back above it (bull; mirrored for bear).
   Each level is swept once per day.
5. Impulse + Fib: after the sweep, a sweep_tf close beyond the latest confirmed ltf swing high (BOS) fixes the
   impulse low (lowest low since the sweep) and high (highest high from that low to the BOS bar). Fib drawn only
   then; Golden Pocket = [fib_min, fib_max] retracement (0.50-0.618), plus the fast pocket 0.30-0.382 if
   allow_fast_fib. Setup expires after setup_expiry_bars sweep_tf bars.
6. Zone tap + invalidation (5m): a 5m low inside the pocket = tap. Before the tap, a 5m high reaching the opposing
   1H zone (invalidate_on_opposing_1h), or a 5m close below the impulse low, kills the setup.
7. Volume filter (use_volume_filter): mean tick volume of the pullback 5m bars (BOS -> tap) below the impulse's
   (sweep -> BOS) and the rejection bar's volume above the pullback mean.
8. Trigger (within tap_expiry_bars of the tap): a 5m rejection candle (bull close in the top rej_close_frac of its
   range). entry_mode pending_stop: buy stop entry_offset_pips above its high, valid pending_expiry_bars 5m bars,
   cancelled if the stop price trades first; 5m_close: strong rejection (close above the pocket and the prior 5m
   high) -> market at the next M1 open.
9. Stop: beyond the impulse low (sl_anchor structure) or the pocket's far edge (gp), plus sl_buffer_pips; widened
   to sl_min_pips, skipped beyond sl_max_pips. pip = pip_size (pip_mode fixed, XAU 0.10 or 1.00) or pip_size % of
   the prior 14-day ATR (pip_mode atr_pct). Skipped if (opposing 1H zone - entry) / risk < min_rr_to_opposing_1h.
10. Management on M1 bid/ask (stop first inside a bar, target and partial from the next bar, gaps at the open):
   risk_free_at_1r closes partial_frac at +1R and leaves the stop at the original level; defensive_be moves the
   stop to entry once MFE >= be_trigger_r and a 5m close breaks the prior 5m low (bull); target tp_r_normal
   (tp_r_dec_jan in Dec / Jan); flat at flat_et. Risk scale dec_jan_risk_scale in Dec / Jan (risk_scale column).
11. Day discipline (NY day): max_losses_per_day (loss = r <= -0.25), stop_after_first_win (win = r >= +0.25),
   losing_streak_filter: after 2 straight losses, A+ only (volume filter + 1D agreement + a 1H flip under the
   pocket) until a win or a new week (else one bad run could block trading for good).
XAUUSD history on disk is bid-only: ask = bid + 0.25 (five_market FIXED_SPREAD), a modelled spread.
"""
import argparse
import itertools
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as sw

import five_market_atr_screen as fm
import screen_kit as sk
from msle.features import trading_day_ids

SEAL = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp())
DEFAULTS = {"swing_lookback": 3, "ltf_swing_lookback": 2, "h1_swing_lookback": 5, "require_daily_agree": True, "box_confirm_closes": 1,
            "disp_atr_mult": 1.0, "zone_pad_atr": 0.25, "zone_merge_atr": 0.5, "min_rr_to_opposing_1h": 1.5, "invalidate_on_opposing_1h": True,
            "sweep_tf": 15, "setup_expiry_bars": 16, "fib_min": 0.5, "fib_max": 0.618, "allow_fast_fib": False,
            "use_volume_filter": True, "entry_mode": "pending_stop", "pending_expiry_bars": 3, "tap_expiry_bars": 6,
            "rej_close_frac": 0.5, "entry_offset_pips": 1.0, "sl_anchor": "structure", "sl_buffer_pips": 5.0,
            "sl_min_pips": 35.0, "sl_max_pips": 50.0, "pip_mode": "fixed", "pip_size": 0.10,
            "risk_free_at_1r": True, "partial_frac": 0.5, "defensive_be": True, "be_trigger_r": 0.55,
            "tp_r_normal": 2.5, "tp_r_dec_jan": 2.0, "dec_jan_risk_scale": 0.5, "max_losses_per_day": 2,
            "stop_after_first_win": True, "losing_streak_filter": True, "require_1h_flip": False,
            "entry_start_et": "02:00", "entry_end_et": "12:00", "flat_et": "16:00"}
LOSS_R, WIN_R = -0.25, 0.25


def check(p) -> dict:
    p = {**DEFAULTS, **sk.typed(p or {}, DEFAULTS)}
    if unknown := set(p) - set(DEFAULTS) - {"symbol"}:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    if p["entry_mode"] not in ("pending_stop", "5m_close"):
        raise ValueError("entry_mode must be pending_stop or 5m_close")
    if p["sl_anchor"] not in ("structure", "gp") or p["pip_mode"] not in ("fixed", "atr_pct"):
        raise ValueError("sl_anchor structure|gp, pip_mode fixed|atr_pct")
    if p["sweep_tf"] not in (15, 30):
        raise ValueError("sweep_tf must be 15 or 30")
    if not 0 < p["fib_min"] < p["fib_max"] < 1 or not 0 < p["sl_min_pips"] <= p["sl_max_pips"]:
        raise ValueError("need 0 < fib_min < fib_max < 1 and 0 < sl_min_pips <= sl_max_pips")
    if not 0 < p["partial_frac"] < 1 or p["tp_r_normal"] <= 1 or p["tp_r_dec_jan"] <= 1:
        raise ValueError("partial_frac in (0, 1), targets > 1R")
    for k in ("entry_start_et", "entry_end_et", "flat_et"):
        sk.hhmm(p[k])
    return p


def key_of(sym, p) -> str:
    diff = {k: v for k, v in p.items() if k != "symbol" and DEFAULTS.get(k) != v}
    base = sk.slug("topdown_gp", sym)
    return base + ("__" + sk.slug(*[f"{k}_{v}" for k, v in sorted(diff.items())]) if diff else "")


# ---- bars, swings, bias -------------------------------------------------------------------------------------
def tf_bars(ts, loc, m, vol, tf_min) -> dict:
    """OHLCV of tf-minute buckets on ET wall clock from 17:00; t_close = the bucket end (UTC)."""
    b = (loc - 17 * 3600) // (tf_min * 60)
    first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    last = np.r_[first[1:] - 1, len(ts) - 1]
    end_loc = (b[first] + 1) * tf_min * 60 + 17 * 3600
    return {"o": m["o"][first], "h": np.maximum.reduceat(m["h"], first), "l": np.minimum.reduceat(m["l"], first),
            "c": m["c"][last], "v": np.add.reduceat(vol, first).astype(np.float64), "first": first, "last": last,
            "t_open": ts[first], "t_close": ts[first] + (end_loc - loc[first])}


def pivots(h, l, k) -> pd.DataFrame:
    """Confirmed swings: (conf = confirming bar index j+k, j, kind +1 high / -1 low, price). Non-repainting."""
    n = len(h)
    if n < 2 * k + 1:
        return pd.DataFrame(columns=["conf", "j", "kind", "price"])
    wh, wl = sw(h, k).max(1), sw(l, k).min(1)                   # w[i] = over [i, i+k)
    j = np.arange(k, n - k)
    hi = (h[j] > wh[j - k]) & (h[j] >= wh[j + 1])
    lo = (l[j] < wl[j - k]) & (l[j] <= wl[j + 1])
    df = pd.concat([pd.DataFrame({"conf": j[hi] + k, "j": j[hi], "kind": 1, "price": h[j][hi]}),
                    pd.DataFrame({"conf": j[lo] + k, "j": j[lo], "kind": -1, "price": l[j][lo]})])
    return df.sort_values(["conf", "j"]).reset_index(drop=True)


def bias(bars, piv, confirm_closes=1) -> dict:
    """Bias after each bar close (+1 BULL, -1 BEAR, 0 NEUTRAL) and the No-Trade Box (NaN when none)."""
    n = len(bars["c"])
    st, lo_box, hi_box = np.zeros(n, np.int8), np.full(n, np.nan), np.full(n, np.nan)
    highs, lows, state, box, out_n = [], [], 0, None, 0
    by = piv.groupby("conf")
    conf = dict(list(by))
    for i in range(n):
        if i in conf:
            for kind, price in conf[i][["kind", "price"]].itertuples(index=False):
                (highs if kind > 0 else lows).append(price)
            if len(highs) >= 2 and len(lows) >= 2:
                hh, hl = highs[-1] > highs[-2], lows[-1] > lows[-2]
                if hh and hl:
                    state, box = 1, None
                elif not hh and not hl:
                    state, box = -1, None
                else:
                    state, box, out_n = 0, (lows[-1], highs[-1]), 0
        c = bars["c"][i]
        if state == 0 and box is not None:
            side = 1 if c > box[1] else -1 if c < box[0] else 0
            out_n = out_n + 1 if side and np.sign(out_n or side) == side else (side if side else 0)
            if abs(out_n) >= confirm_closes:
                state, box, out_n = int(np.sign(out_n)), None, 0
        elif state == 1 and lows and c < lows[-1]:
            state = -1
        elif state == -1 and highs and c > highs[-1]:
            state = 1
        st[i] = state
        if box is not None:
            lo_box[i], hi_box[i] = box
    return {"state": st, "box_lo": lo_box, "box_hi": hi_box, "t": bars["t_close"]}


def at(series_t, t) -> np.ndarray:
    """Index of the last bar closed at or before t (-1: none yet)."""
    return np.searchsorted(series_t, t, side="right") - 1


def atr(b, n=14) -> np.ndarray:
    """ATR(n) of the n bars before each bar (causal for decisions at that bar's close and after)."""
    pc = np.r_[b["c"][0], b["c"][:-1]]
    tr = np.maximum(b["h"], pc) - np.minimum(b["l"], pc)
    cs = np.r_[0.0, np.cumsum(tr)]
    out = np.full(len(tr), np.nan)
    out[n:] = (cs[n:-1] - cs[:-n - 1]) / n
    return out


def levels_1h(b, k, disp_mult) -> pd.DataFrame:
    """1H swing levels with confirm time, first close beyond them (break) and whether that break displaced."""
    pv = pivots(b["h"], b["l"], k)
    a = atr(b)
    rows = []
    for conf, kind, price in pv[["conf", "kind", "price"]].itertuples(index=False):
        c = b["c"][conf + 1:conf + 2001]
        hit = np.flatnonzero(c > price if kind > 0 else c < price)
        bi = conf + 1 + hit[0] if len(hit) else None
        disp = bi is not None and np.isfinite(a[bi]) and abs(b["c"][bi] - b["o"][bi]) >= disp_mult * a[bi]
        rows.append((kind, price, b["t_close"][conf], b["t_close"][bi] if bi is not None else np.inf, disp))
    return pd.DataFrame(rows, columns=["kind", "price", "conf_t", "break_t", "disp"])


class Zones:
    """1H S&R query at time t (only levels confirmed / broken by t)."""

    def __init__(self, lv, b1h, p):
        self.kind, self.price = lv["kind"].to_numpy(), lv["price"].to_numpy()
        self.conf, self.brk, self.disp = lv["conf_t"].to_numpy(), lv["break_t"].to_numpy(), lv["disp"].to_numpy()
        self.a, self.t, self.p = atr(b1h), b1h["t_close"], p

    def atr_at(self, t) -> float:
        i = at(self.t, t)
        return float(self.a[i]) if i >= 0 and np.isfinite(self.a[i]) else np.nan

    def opposing(self, t, ref, d) -> float:
        """Near edge of the nearest opposing zone beyond ref in direction d (inf if none)."""
        unbroken = (self.kind == d) & (self.conf <= t) & (self.brk > t)        # swing highs above for a long
        flipped = (self.kind == -d) & self.disp & (self.brk <= t)              # support broken down -> resistance
        cand = (unbroken | flipped) & (d * (self.price - ref) > 0)
        if not cand.any():
            return np.inf * d
        a = self.atr_at(t)
        a = a if np.isfinite(a) else 0.0
        px, rec = self.price[cand], np.where(flipped[cand], self.brk[cand], self.conf[cand])
        near = px[np.argmin(d * (px - ref))]
        close = np.abs(px - near) <= self.p["zone_merge_atr"] * a
        pick = px[close][np.argmax(rec[close])]                                # most recent of a close pair
        return pick - d * self.p["zone_pad_atr"] * a

    def flip_under(self, t, lo, hi, d) -> bool:
        """A flipped zone (broken resistance -> support for d=+1) overlapping [lo, hi]."""
        a = self.atr_at(t)
        pad = self.p["zone_pad_atr"] * (a if np.isfinite(a) else 0.0)
        m = (self.kind == d) & self.disp & (self.brk <= t)
        return bool(((self.price[m] + pad >= lo) & (self.price[m] - pad <= hi)).any())


# ---- small pure steps of the state machine -------------------------------------------------------------------
def armed_step(st, h5, l5, p):
    """One 5m bar for an armed setup: ('dead_opp_1h', None) if it reached the opposing 1H zone before any tap,
    ('tap', zone) if its low (bull) / high (bear) entered a pocket, else ('wait', None). Opposing zone first: a bar
    that does both counts as reaching the zone (no pullback-first proof inside one bar)."""
    d = st["d"]
    adv, fav = (l5, h5) if d > 0 else (h5, l5)
    if p["invalidate_on_opposing_1h"] and d * (fav - st["opp"]) >= 0:
        return "dead_opp_1h", None
    hit = [z for z in st["zones"] if d * (adv - z[1]) <= 0]          # z = (far edge, near edge)
    return ("tap", hit[0]) if hit else ("wait", None)


def outcome(r) -> int:
    """-1 a loss (r <= -0.25R), +1 a win (r >= +0.25R), 0 a scratch (e.g. +0.5R partial then stopped at -0.5R)."""
    return -1 if r <= LOSS_R else 1 if r >= WIN_R else 0


def day_blocked(losses_today, won_today, p) -> bool:
    return bool((p["max_losses_per_day"] and losses_today >= p["max_losses_per_day"]) or
                (p["stop_after_first_win"] and won_today))


# ---- trade management ---------------------------------------------------------------------------------------
def manage(a, ctx, j0, side, entry, stop, R, tp_r, p, comm) -> dict:
    """Manage one filled trade on M1 from fill bar j0. Returns r (net, per 1R), exit info, flags."""
    n, flat = len(a["ts"]), sk.hhmm(p["flat_et"])
    adv, fav, opn = (a["bid_l"], a["bid_h"], a["bid_o"]) if side > 0 else (a["ask_h"], a["ask_l"], a["ask_o"])
    tp, one_r = entry + side * tp_r * R, entry + side * R
    qty, real, partial, be, mfe, sl = 1.0, 0.0, False, False, 0.0, stop
    j, why, x = j0, 0, np.nan
    last5, c5, l5, h5 = ctx["last5"], ctx["b5"]["c"], ctx["b5"]["l"], ctx["b5"]["h"]
    while j < n:
        if j > j0 and (ctx["etmin"][j] >= flat or ctx["day"][j] != ctx["day"][j0]):
            x, why, t_out = opn[j], 0, a["ts"][j]
            break
        if side * (adv[j] - sl) <= 0:                                       # stop first (gap: at the open)
            x = opn[j] if (j > j0 and side * (opn[j] - sl) <= 0) else sl
            why, t_out = 1, a["ts"][j] + 60
            break
        if j > j0:
            if p["risk_free_at_1r"] and not partial and side * (fav[j] - one_r) >= 0:
                real += p["partial_frac"] * R
                qty, partial = 1.0 - p["partial_frac"], True
            if side * (fav[j] - tp) >= 0:
                x, why, t_out = tp, 2, a["ts"][j] + 60
                break
        mfe = max(mfe, side * (fav[j] - entry))
        k = last5[j]
        if p["defensive_be"] and not be and k > 0 and mfe >= p["be_trigger_r"] * R:
            if (c5[k] < l5[k - 1]) if side > 0 else (c5[k] > h5[k - 1]):
                sl, be = entry, True
        j += 1
    if j >= n:
        return None
    real += qty * side * (x - entry)
    return {"r": (real - comm) / R, "exit": x, "t_out": int(t_out), "why": why, "partial": partial, "be": be,
            "j_out": j}


# ---- engine -------------------------------------------------------------------------------------------------
def prepare(a) -> dict:
    """Everything that does not depend on the parameters but the swing lookbacks (cached per data)."""
    ts = a["ts"]
    loc = sk.et_local(ts)
    m = fm.mids(a)
    ctx = {"etmin": (loc % 86400) // 60, "day": trading_day_ids(ts), "loc": loc, "m": m}
    vol = a["volume"].astype(np.float64)
    for tf in (5, 15, 30, 60, 240, 1440):
        ctx[tf] = tf_bars(ts, loc, m, vol, tf)
    b5 = ctx[5]
    ctx["b5"] = b5
    last5 = np.full(len(ts), -1, np.int64)
    last5[b5["last"]] = np.arange(len(b5["last"]))
    ctx["last5"] = last5
    days, d_atr = fm.daily_atr(ts, m)
    ctx["d_atr"] = dict(zip(days, d_atr))
    # session ranges per trading day: Asia 18:00-02:00 ET, London 02:00-08:00 ET
    mins, day = ctx["etmin"], ctx["day"]
    asia = (mins >= 18 * 60) | (mins < 2 * 60)
    lon = (mins >= 2 * 60) & (mins < 8 * 60)
    ses = {}
    for name, mask in (("asia", asia), ("london", lon)):
        g = pd.DataFrame({"d": day[mask], "h": m["h"][mask], "l": m["l"][mask]}).groupby("d").agg(h=("h", "max"), l=("l", "min"))
        ses[name] = {d: (r.h, r.l) for d, r in g.iterrows()}
    ctx["ses"] = ses
    return ctx


def simulate(a, p, ctx=None, sym="XAUUSD", mirror=False) -> pd.DataFrame:
    """All trades of the playbook with params p on M1 dict a. mirror: also return the opposite-side trade of each
    fill (same time, stop distance and management) for the random-direction control."""
    p = check(p)
    ctx = ctx or prepare(a)
    k, kl = int(p["swing_lookback"]), int(p["ltf_swing_lookback"])
    b4, b1d, b1h, bs, b5 = ctx[240], ctx[1440], ctx[60], ctx[int(p["sweep_tf"])], ctx["b5"]
    bias4 = bias(b4, pivots(b4["h"], b4["l"], k), int(p["box_confirm_closes"]))
    bias1 = bias(b1d, pivots(b1d["h"], b1d["l"], k), 1)
    zones = Zones(levels_1h(b1h, int(p["h1_swing_lookback"]), p["disp_atr_mult"]), b1h, p)
    pvs = pivots(bs["h"], bs["l"], kl)
    ph = pvs[pvs["kind"] > 0]
    pl_ = pvs[pvs["kind"] < 0]
    ph_t, ph_px = bs["t_close"][ph["conf"].to_numpy()], ph["price"].to_numpy()
    pl_t, pl_px = bs["t_close"][pl_["conf"].to_numpy()], pl_["price"].to_numpy()
    comm = fm.COMM.get(sym, 0.0)
    e0, e1 = sk.hhmm(p["entry_start_et"]), sk.hhmm(p["entry_end_et"])
    ses = ctx["ses"]
    s_min = (sk.et_local(bs["t_close"] - 60) % 86400) // 60                  # ET minute of each bar's last minute
    s_day = trading_day_ids(bs["t_close"] - 60)
    b5_min = (sk.et_local(b5["t_close"] - 60) % 86400) // 60
    b5_day = trading_day_ids(b5["t_close"] - 60)

    trades, mirrors, funnel = [], [], dict.fromkeys(
        ("sweep", "dead_no_bos", "bos", "dead_opp_1h", "dead_low", "dead_window", "dead_expired", "tap",
         "dead_no_rejection", "rejection", "skip_sl_max", "skip_rr_1h", "skip_stop_first", "skip_untriggered",
         "skip_pip", "fill"), 0)
    state, swept, cur_day = None, set(), None
    losses_today, won_today, streak = 0, False, 0
    js, n5, i5 = 0, len(b5["c"]), 0
    while i5 < n5:
        t = b5["t_close"][i5]
        d5 = b5_day[i5]
        if d5 != cur_day:
            if cur_day is not None and (d5 + 3) // 7 != (cur_day + 3) // 7:
                streak = 0                                                   # a new week ends the A+ streak mode
            cur_day, state, swept, losses_today, won_today = d5, None, set(), 0, False
        aplus = p["losing_streak_filter"] and streak >= 2
        blocked = day_blocked(losses_today, won_today, p)
        fill = None
        # -- 5m: tap / invalidation / trigger for an armed setup
        if state and state["stage"] in ("armed", "tapped") and not blocked:
            d = state["d"]
            o5, h5, l5, c5, v5 = (b5[x][i5] for x in "ohlcv")
            adv5, fav5 = (l5, h5) if d > 0 else (h5, l5)
            if d * (c5 - state["low"]) < 0 or b5_min[i5] > e1:
                funnel["dead_low" if d * (c5 - state["low"]) < 0 else "dead_window"] += 1
                state = None
            elif state["stage"] == "armed":
                step, zone = armed_step(state, h5, l5, p)
                if step == "dead_opp_1h":
                    funnel["dead_opp_1h"] += 1
                    state = None
                elif step == "tap":
                    funnel["tap"] += 1
                    state.update(stage="tapped", tap=i5, zone=zone)
            if state and state["stage"] == "tapped":
                if i5 - state["tap"] > p["tap_expiry_bars"]:
                    funnel["dead_no_rejection"] += 1
                    state = None
                else:
                    rng5 = h5 - l5
                    rej = rng5 > 0 and d * (c5 - o5) > 0 and \
                        (c5 >= l5 + p["rej_close_frac"] * rng5 if d > 0 else c5 <= h5 - p["rej_close_frac"] * rng5)
                    if rej and p["entry_mode"] == "5m_close":
                        prev = b5["h"][i5 - 1] if d > 0 else b5["l"][i5 - 1]
                        rej = d * (c5 - prev) > 0 and d * (c5 - state["zone"][1]) > 0
                    if rej and (p["use_volume_filter"] or aplus):
                        pb = b5["v"][state["bos5"] + 1:i5 + 1]
                        rej = len(pb) > 0 and pb.mean() < state["imp_vol"] and v5 > pb.mean()
                    if rej and aplus:
                        rej = bias1["state"][at(bias1["t"], t)] == d and \
                            zones.flip_under(t, min(state["zone"]), max(state["zone"]), d)
                    if rej and p["require_1h_flip"]:
                        rej = zones.flip_under(t, min(state["zone"]), max(state["zone"]), d)
                    if rej:
                        funnel["rejection"] += 1
                        fill = order(a, ctx, state, i5, p, zones, t)
                        if isinstance(fill, str):
                            funnel[fill] += 1
                            fill = None
                        state = None
        if fill:
            funnel["fill"] += 1
            j0, side, entry, stop, R, info = fill
            dec_jan = datetime.fromtimestamp(int(a["ts"][j0]), UTC).month in (12, 1)
            tp_r = p["tp_r_dec_jan"] if dec_jan else p["tp_r_normal"]
            out = manage(a, ctx, j0, side, entry, stop, R, tp_r, p, comm)
            if out is None:
                break
            spread = a["ask_o"][j0] - a["bid_o"][j0]
            trades.append({"t_in": int(a["ts"][j0]), "t_out": out["t_out"], "side": side, "entry": entry, "stop": stop,
                           "exit": out["exit"], "r": out["r"], "cost_r": (spread + comm) / R, "R": R, "why": out["why"],
                           "risk_scale": p["dec_jan_risk_scale"] if dec_jan else 1.0, "partial": out["partial"],
                           "be_moved": out["be"], "tp_r": tp_r, **info})
            if mirror:
                ms = -side
                me = a["ask_o"][j0] if ms > 0 else a["bid_o"][j0]
                mo = manage(a, ctx, j0, ms, me, me - ms * R, R, tp_r, p, comm)
                mirrors.append(mo["r"] if mo else np.nan)
            res = outcome(out["r"])
            if res < 0:
                losses_today, streak = losses_today + 1, streak + 1
            elif res > 0:
                won_today, streak = True, 0
            state = None
            i5 = max(i5 + 1, int(np.searchsorted(b5["t_close"], out["t_out"], side="left")))
            while js < len(bs["c"]) and bs["t_close"][js] <= b5["t_close"][min(i5, n5 - 1)] - 1:
                js += 1
            continue
        # -- sweep_tf bars closed by t: sweep / BOS / expiry
        while js < len(bs["c"]) and bs["t_close"][js] <= t:
            j, tj = js, bs["t_close"][js]
            js += 1
            if s_day[j] != cur_day or blocked:
                continue
            if state and state["stage"] == "swept":
                d = state["d"]
                if d * (state["low"] - (bs["l"][j] if d > 0 else bs["h"][j])) > 0:
                    state.update(low=bs["l"][j] if d > 0 else bs["h"][j], low_j=j)
                if d * (bs["c"][j] - state["bos"]) > 0:
                    lo, hi_ = state["low"], (bs["h"] if d > 0 else bs["l"])[state["low_j"]:j + 1]
                    hi = hi_.max() if d > 0 else hi_.min()
                    rg = hi - lo
                    zs = [(hi - p["fib_max"] * rg, hi - p["fib_min"] * rg)]        # (far edge, near edge), both sides
                    if p["allow_fast_fib"]:
                        zs.append((hi - 0.382 * rg, hi - 0.30 * rg))
                    bos5 = int(at(b5["t_close"], tj))
                    s5 = int(at(b5["t_close"], bs["t_open"][state["sweep_j"]]))
                    imp = b5["v"][s5 + 1:bos5 + 1]
                    funnel["bos"] += 1
                    state.update(stage="armed", hi=hi, zones=zs, bos5=bos5, imp_vol=imp.mean() if len(imp) else 0.0,
                                 opp=zones.opposing(tj, hi, d), expire=j + p["setup_expiry_bars"], bos_t=tj)
                elif j > state["expire"]:
                    funnel["dead_no_bos"] += 1
                    state = None
                continue
            if state and state["stage"] in ("armed", "tapped"):
                if j > state["expire"]:
                    funnel["dead_expired"] += 1
                    state = None
                continue
            if state is None and e0 <= s_min[j] <= e1:
                i4, i1 = at(bias4["t"], tj), at(bias1["t"], tj)
                b_4 = int(bias4["state"][i4]) if i4 >= 0 else 0
                b_1 = int(bias1["state"][i1]) if i1 >= 0 else 0
                if b_4 == 0 or ((p["require_daily_agree"] or aplus) and b_1 != b_4):
                    continue
                d = b_4
                for name, ready in (("asia", 2 * 60), ("london", 8 * 60)):
                    lv = ses[name].get(cur_day)
                    if lv is None or s_min[j] < ready or (name, d) in swept:
                        continue
                    level = lv[1] if d > 0 else lv[0]
                    ext, c = (bs["l"][j] if d > 0 else bs["h"][j]), bs["c"][j]
                    if d * (level - ext) > 0 and d * (c - level) > 0:
                        tp_t, tp_px = (ph_t, ph_px) if d > 0 else (pl_t, pl_px)
                        q = np.flatnonzero((tp_t <= tj) & (d * (tp_px - c) > 0))
                        if not len(q):
                            continue
                        swept.add((name, d))
                        funnel["sweep"] += 1
                        state = {"stage": "swept", "d": d, "session": name, "sweep_j": j, "low": ext, "low_j": j,
                                 "bos": tp_px[q[-1]], "expire": j + p["setup_expiry_bars"], "bias4": b_4, "bias1": b_1}
                        break
        i5 += 1
    df = pd.DataFrame(trades)
    if len(df):
        assert df["t_in"].max() < SEAL, "2025+ must stay sealed"
        df["r_gross"] = df["r"] + df["cost_r"]
    if mirror:
        df["r_mirror"] = mirrors
    df.attrs["funnel"] = funnel
    return df


def order(a, ctx, st, i5, p, zones, t):
    """Turn a confirmed rejection into a fill: (j0, side, entry, stop, R, info), or the skip reason, or None
    (data end)."""
    d, b5 = st["d"], ctx["b5"]
    day = ctx["day"][b5["last"][i5]]
    pip = p["pip_size"] if p["pip_mode"] == "fixed" else ctx["d_atr"].get(day, np.nan) * p["pip_size"] / 100
    if not np.isfinite(pip) or pip <= 0:
        return "skip_pip"
    anchor = st["low"] if p["sl_anchor"] == "structure" else st["zone"][0]
    j = b5["last"][i5] + 1                                                    # first M1 after the 5m close
    if j >= len(a["ts"]):
        return None
    if p["entry_mode"] == "5m_close":
        px = a["ask_o"][j] if d > 0 else a["bid_o"][j]
    else:
        px = (b5["h"][i5] if d > 0 else b5["l"][i5]) + d * p["entry_offset_pips"] * pip
    stop = anchor - d * p["sl_buffer_pips"] * pip
    dist = d * (px - stop)
    if dist < p["sl_min_pips"] * pip:
        stop, dist = px - d * p["sl_min_pips"] * pip, p["sl_min_pips"] * pip
    if dist > p["sl_max_pips"] * pip + 1e-9:
        return "skip_sl_max"
    opp = zones.opposing(t, px, d)
    if np.isfinite(opp) and d * (opp - px) / dist < p["min_rr_to_opposing_1h"]:
        return "skip_rr_1h"
    info = {"setup": st["session"], "bias4": st["bias4"], "bias1": st["bias1"], "sl_pips": dist / pip,
            "pip": pip, "rr_to_1h": d * (opp - px) / dist if np.isfinite(opp) else np.nan}
    if p["entry_mode"] == "5m_close":
        return j, d, px, stop, d * (px - stop), info
    end = b5["last"][min(i5 + int(p["pending_expiry_bars"]), len(b5["last"]) - 1)]
    trig, adv = (a["ask_h"], a["bid_l"]) if d > 0 else (a["ask_l"], a["bid_h"])
    opn = a["ask_o"] if d > 0 else a["bid_o"]
    for jj in range(j, end + 1):
        if d * (adv[jj] - stop) <= 0:
            return "skip_stop_first"                                          # stop traded before the trigger
        if d * (trig[jj] - px) >= 0:
            e = max(px, opn[jj]) if d > 0 else min(px, opn[jj])
            return jj, d, e, stop, d * (e - stop), info
    return "skip_untriggered"


def run(params=None, sym="XAUUSD", export=True, data=None, ctx=None, out_dir=None) -> dict:
    p = check(params)
    a = data or fm.load(sym)
    if "missing" in a:
        return {"status": "WAITING DATA", "why": f"missing {a['missing']}"}
    ctx = ctx or prepare(a)
    df = simulate(a, p, ctx, sym, mirror=True)
    out = {"symbol": sym, "params": p, "key": key_of(sym, p), "status": "READY", "funnel": df.attrs["funnel"]}
    if len(df) < 3:
        return {**out, "stats": {"trades": len(df)}}
    stressed = simulate(sk.widen(a, 1.5), p, ctx, sym)
    rng = np.random.default_rng(7)
    ok = np.isfinite(df["r_mirror"].to_numpy())
    pick = rng.integers(0, 2, size=(500, ok.sum()))
    ctrl = np.where(pick == 0, df["r"].to_numpy()[ok], df["r_mirror"].to_numpy()[ok]).mean(1)
    corr = sk.daily_corr(df["t_in"].to_numpy(), df["r"].to_numpy(),
                         ["five_market__xauusd__1_xau_ny_mom", "five_market__eurusd__4_eurusd_fade_short"])
    rw = df["r"] * df["risk_scale"]
    out["stats"] = {**sk.summary(df["r"], df["r_gross"], df["cost_r"], df["t_in"]),
                    "net_R_1.5x_exact": float(stressed["r"].mean()) if len(stressed) else np.nan,
                    "risk_weighted_sum_R": float(rw.sum()), "ctrl_R": float(ctrl.mean()),
                    "p_ctrl": float((ctrl >= df["r"].mean()).mean()), "partial_share": float(df["partial"].mean()),
                    "be_share": float(df["be_moved"].mean()), "sl_pips_med": float(df["sl_pips"].median()),
                    **{f"exit_{w}": float((df["why"] == i).mean()) for i, w in enumerate(("time", "stop", "target"))},
                    "long_n": int((df["side"] > 0).sum()), "short_n": int((df["side"] < 0).sum()),
                    "corr_#1": corr["five_market__xauusd__1_xau_ny_mom"],
                    "corr_#4": corr["five_market__eurusd__4_eurusd_fade_short"]}
    if export:
        cols = ["risk_scale", "partial", "be_moved", "tp_r", "setup", "sl_pips"]
        lab = (f"top-down GP {sym} pip {p['pip_size']}{'' if p['pip_mode'] == 'fixed' else '%ATR'} {p['entry_mode']}"
               f"{' vol' if p['use_volume_filter'] else ' no-vol'}")
        out["file"] = str(sk.export_trades(
            out["key"], lab, sym, "topdown_structure_gp", t_in=df["t_in"], t_out=df["t_out"], side=df["side"],
            entry=df["entry"], stop=df["stop"], exit=df["exit"], r=df["r"], r_gross=df["r_gross"], cost_r=df["cost_r"],
            R=df["R"], why=df["why"], extra={c: df[c].to_numpy() for c in cols},
            meta={"params": p, "cost_note": "bid-only, ask = bid + fixed spread" if sym in fm.FIXED_SPREAD else "real bid/ask",
                  "partials": "r includes the partial close; prop sim marks full size until exit (conservative)"},
            out=out_dir))
    return out


GRID = [{"pip_size": ps, "use_volume_filter": v, "entry_mode": m}
        for ps, v, m in itertools.product((0.10, 1.00), (True, False), ("pending_stop", "5m_close"))]


def parse_set(items) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        d = DEFAULTS.get(k)
        out[k] = (v.lower() in ("1", "true", "yes")) if isinstance(d, bool) else \
            (type(d)(v) if isinstance(d, (int, float)) and not isinstance(d, bool) else (None if v == "none" else v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--grid", action="store_true", help="pip 0.10 / 1.00 x volume filter on / off x pending_stop / 5m_close")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()
    base = parse_set(args.set)
    a = fm.load(args.symbol)
    if "missing" in a:
        raise SystemExit(f"{args.symbol}: WAITING DATA ({a['missing']})")
    ctx = prepare(a)
    rows = []
    for g in (GRID if args.grid else [{}]):
        o = run({**base, **g}, args.symbol, export=not args.no_export, data=a, ctx=ctx)
        rows.append({"pip": o["params"]["pip_size"], "vol": o["params"]["use_volume_filter"],
                     "mode": o["params"]["entry_mode"], **{f"funnel_{k}": v for k, v in o["funnel"].items()}, **o["stats"]})
        print(f"{o['key']}: {o['stats'].get('trades')} trades{'  -> ' + o['file'] if 'file' in o else ''}")
    pd.set_option("display.width", 260, "display.max_columns", 80, "display.float_format", "{:.3f}".format)
    print(f"\n== top-down structure + Golden Pocket, {args.symbol} 2020-2024 (r per 1R, net of modelled costs) ==")
    print(pd.DataFrame(rows).T.to_string(header=False))
    print(json.dumps({"base": base}))


if __name__ == "__main__":
    main()
