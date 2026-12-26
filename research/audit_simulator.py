"""Forensic audit of the research simulator, costs, clocks and data. Read-only; 2020-2024 only.

    PYTHONPATH=python:research:tests python research/audit_simulator.py

Prints PASS / FAIL / NOTE lines with exact numbers, in five sections:
  1 price conservation (zero-cost chained buy-and-hold through all three M1 resolvers and the
    account sim) and gross vs net EV of three failed setups
  2 cost / spread / contract / R math, live sizing through the real gatekeeper, tie-break impact
  3 bar-timestamp convention and UTC <-> London <-> New York clocks on three dates
  4 five hand-verifiable trades
  5 config and data integrity
"""
import dataclasses
import json
import lzma
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

import report_strategies_screen as rs
from backtest import DATA, ROOT, load_m1, m1_arrays, simulate_account, to_bars
from locked_eval import locked_config
from msle.config import load_risk, load_session
from msle.features import NY, hourly_atr, trading_day_ids
from msle.sessions import at_time, in_rollover, in_session
from runner_screen import deadline_ny, trail_exits
from triple_barrier import NO_DATA, SL, TP, VERTICAL, _resolve
from walk_forward import apply_spread_override, build_events

LON, CET = ZoneInfo("Europe/London"), ZoneInfo("Europe/Berlin")
BIG = 1e12
RESULTS = []


def check(ok: bool, what: str, detail: str = "") -> bool:
    RESULTS.append((ok, what))
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + (f": {detail}" if detail else ""))
    return ok


def note(what: str):
    print(f"  [NOTE] {what}")


def head(s: str):
    print(f"\n{'=' * 100}\n{s}\n{'=' * 100}")


def fmt_ts(t) -> str:
    return datetime.fromtimestamp(int(t), UTC).strftime("%Y-%m-%d %H:%M:%S")


def load(sym):
    m1 = load_m1([DATA / f"{sym.lower()}_m1_{y}.parquet" for y in range(2020, 2025)])
    assert m1["ts"].max() < datetime(2025, 1, 1, tzinfo=UTC)
    return m1


# ---- 1 -------------------------------------------------------------------------------------
def conservation(sym, m1):
    A = m1_arrays(apply_spread_override(m1, 0.0), 0.0)
    ts = A["ts"]
    day = trading_day_ids(ts)
    first = np.r_[0, np.flatnonzero(np.diff(day)) + 1]
    t_in = ts[first]
    dl = np.r_[t_in[1:], ts[-1]]
    n = len(t_in)
    raw = A["bid_o"][-1] / A["bid_o"][0] - 1
    raw_c = A["bid_c"][-1] / A["bid_c"][0] - 1
    one = np.ones(n, dtype=np.int64)
    big, zero, nanv = np.full(n, BIG), np.zeros(n), np.full(n, np.nan)
    e1, x1, _, _ = rs.resolve(t_in, one, big, zero, dl, nanv, np.zeros(n, np.int64), ts, A["bid_o"], A["bid_h"],
                              A["bid_l"], A["ask_o"], A["ask_h"], A["ask_l"])
    e2, x2, _, _ = trail_exits(t_in, one, big, big, dl, ts, A["bid_o"], A["bid_h"], A["bid_l"], A["ask_o"],
                               A["ask_h"], A["ask_l"])
    e3, x3, t3, why = _resolve(t_in, nanv, one, big, big, dl, ts, A["bid_o"], A["bid_h"], A["bid_l"], A["bid_c"],
                               A["ask_o"], A["ask_h"], A["ask_l"], A["ask_c"])
    print(f"  {sym}: {n} trading-day trades chained open-to-open, {fmt_ts(ts[0])} -> {fmt_ts(ts[-1])}; "
          f"raw bid_o[-1]/bid_o[0]-1 = {raw:+.6%} (bid_c ratio {raw_c:+.6%})")
    for name, e, x in (("report_strategies.resolve", e1, x1), ("runner_screen.trail_exits", e2, x2),
                       ("triple_barrier._resolve", e3, x3)):
        ok = np.isfinite(e).all() and np.isfinite(x).all()
        tot = np.prod(x / e) - 1 if ok else np.nan
        check(ok and abs(tot - raw) < 1e-9, f"{sym} {name} chained return == raw", f"{tot:+.6%} vs {raw:+.6%}")
    # through the account sim: risk 1% with a 1%-of-price R unit = full notional, so ret = x / e - 1
    L = dataclasses.replace(load_risk(risk_per_trade_pct=1.0), overall_loss_pct=100.0, kelly_fraction=0.0)
    d = 0.01 * e1
    r = (x1 - e1) / d
    taken, ret = simulate_account(t_in, np.r_[t_in[1:], ts[-1]], trading_day_ids(t_in), r, np.zeros(n), nanv, L, 1.0)
    tot = np.prod(1 + ret) - 1
    check(taken.all() and abs(tot - raw) < 1e-9, f"{sym} simulate_account compounding == raw",
          f"{taken.sum()}/{n} taken, {tot:+.6%} vs {raw:+.6%}")


def gross_net_identity(name, tr, A_m1, sym):
    """Gross (mult 0) vs net (mult 1) on the same trades; on deadline exits the gap must be exactly
    (spread + commission) / stop, i.e. one spread per round trip and one commission."""
    g, b = rs.run(tr, A_m1, sym, 0.0), rs.run(tr, A_m1, sym, 1.0)
    spread, comm = rs.COST[sym]
    print(f"  {name}: trades {len(b['r'])}, gross EV {g['r'].mean():+.4f}R ({g['bps'].mean():+.3f} bps), "
          f"net EV {b['r'].mean():+.4f}R ({b['bps'].mean():+.3f} bps incl. spread), "
          f"predicted cost {np.mean((spread + comm) / tr['stop_d']):.4f}R")
    both = g["ok"] & b["ok"]
    gi, bi = np.cumsum(g["ok"]) - 1, np.cumsum(b["ok"]) - 1
    k = np.flatnonzero(both)
    rg, rb = g["r"][gi[k]], b["r"][bi[k]]
    dl = tr["deadline"][k]
    tg, tb = g["t_out"][gi[k]], b["t_out"][bi[k]]
    j = np.minimum(np.searchsorted(A_m1["ts"], tg), len(A_m1["ts"]) - 1)
    bo = A_m1["bid_o"][j]                     # a time exit fills at the deadline bar's open; a stop in the
    timed = ((tg >= dl) & (tg == tb) & (A_m1["ts"][j] == tg)          # bar before it also ends at the deadline
             & np.isclose(g["x"][gi[k]], bo, rtol=0, atol=1e-12) & np.isclose(b["x"][bi[k]], bo + spread * (tr["side"][k] < 0), rtol=0, atol=1e-12))
    gap = (rg - rb)[timed] - ((spread + comm) / tr["stop_d"][k][timed])
    check(timed.any() and np.abs(gap).max() < 1e-9, f"{name}: gross - net == (spread + comm)/stop on time exits",
          f"{timed.sum()} time exits, max |residual| {np.abs(gap).max():.2e}R")
    return g, b


def section1(m1s, rows):
    head("1. PRICE CONSERVATION AND GROSS vs NET")
    for sym, m1 in m1s.items():
        conservation(sym, m1)
    print("\n  session_orb (locked setup: 5M, 30m range, vwap_aligned, SL/TP 2.0/3.0 ATR, 60 min) on XAUUSD:")
    cfg_n = locked_config()
    cfg_g = {**cfg_n, "spread_override": 0.0, "commission_per_lot": 0.0}
    s = load_session()
    eg, en = build_events(m1s["XAUUSD"], cfg_g, s), build_events(m1s["XAUUSD"], cfg_n, s)
    same = len(eg["t0"]) == len(en["t0"]) and (eg["t0"] == en["t0"]).all() and (eg["side"] == en["side"]).all()
    check(same, "session_orb: identical signals at zero and full cost", f"{len(eg['t0'])} vs {len(en['t0'])}")
    cost = (cfg_n["spread_override"] + cfg_n["commission_per_lot"] / cfg_n["contract_size"]) / en["sl_d"]
    print(f"    every signal: gross EV {eg['r_net'].mean():+.4f}R, net EV {en['r_net'].mean():+.4f}R, "
          f"gross-net {eg['r_net'].mean() - en['r_net'].mean():.4f}R; mean (0.25+0.07)/SL = {cost.mean():.4f}R; "
          f"TP-first rate gross {eg['y'].mean():.3f} net {en['y'].mean():.3f}")
    tv = (eg["reason"] == VERTICAL) & (en["reason"] == VERTICAL) & (eg["t1"] == en["t1"])
    res = (eg["r_net"] - en["r_net"])[tv] - cost[tv]
    check(np.abs(res).max() < 1e-9, "session_orb: gross - net == one spread + one commission on time exits",
          f"{tv.sum()} time exits, max |residual| {np.abs(res).max():.2e}R")
    sl = en["reason"] == SL
    floor_r = -1 - (cfg_n["commission_per_lot"] / cfg_n["contract_size"]) / en["sl_d"]
    at_stop = np.isclose(en["r_net"], floor_r)
    check((en["r_net"][sl] <= floor_r[sl] + 1e-9).all(),
          "session_orb: a stop-out costs -1R - commission, never an extra spread (gaps only worse)",
          f"{at_stop[sl].sum()} of {sl.sum()} stop-outs exactly at -1R - comm_r, rest gapped through")
    for name in ("xau_asian_drift / 00:00 UTC all", "eur_pre_ecb_fix / 08:00-13:15 London, no month-end"):
        sym, tr, A = rows[name]
        gross_net_identity(name, tr, A, sym)


# ---- 2 -------------------------------------------------------------------------------------
def flat_market(spread):
    ts = np.arange(10, dtype=np.int64) * 60
    bid = np.full(10, 100.0)
    return ts, bid, bid, bid, bid + spread, bid + spread, bid + spread


def section2(m1s):
    head("2. COSTS, SPREAD, CONTRACT SIZE, R MATH, SIZING")
    check(rs.COST["XAUUSD"] == (0.25, 0.07), "XAUUSD cost: spread 0.25 + $7/lot / 100 oz = 0.07 per oz",
          f"{rs.COST['XAUUSD']}")
    sp, cm = rs.COST["EURUSD"]
    check(np.isclose(sp, 1.5e-5) and np.isclose(cm, 5e-5), "EURUSD cost: 0.15 pip spread + $5/lot / 100k = 0.5 pip",
          f"spread {sp / 1e-4:.2f} pip, commission {cm / 1e-4:.2f} pip, total {(sp + cm) / 1e-4:.2f} pip")
    cfg = locked_config()
    check(cfg["commission_per_lot"] / cfg["contract_size"] == 0.07, "triple_barrier comm_r = 7 / 100 / SL",
          f"{cfg['commission_per_lot']} / {cfg['contract_size']}")
    # one spread per round trip, all resolvers, both sides, flat market
    ts, bo, bh, bl, ao, ah, al = flat_market(0.3)
    n1 = lambda v, dt=np.float64: np.array([v], dtype=dt)       # noqa: E731
    for s in (1, -1):
        e, x, _, _ = rs.resolve(n1(0, np.int64), n1(s, np.int64), n1(5.0), n1(0.0), n1(300, np.int64), n1(np.nan),
                                n1(0, np.int64), ts, bo, bh, bl, ao, ah, al)
        e2, x2, _, _ = trail_exits(n1(0, np.int64), n1(s, np.int64), n1(5.0), n1(5.0), n1(300, np.int64), ts, bo, bh,
                                   bl, ao, ah, al)
        e3, x3, _, _ = _resolve(n1(0, np.int64), n1(np.nan), n1(s, np.int64), n1(5.0), n1(5.0), n1(300, np.int64), ts,
                                bo, bh, bl, bo, ao, ah, al, ao)
        pnl = [(xx[0] - ee[0]) * s for ee, xx in ((e, x), (e2, x2), (e3, x3))]
        check(np.allclose(pnl, -0.3), f"{'long' if s > 0 else 'short'} round trip on a flat market costs one spread",
              f"entry {e[0]:.2f} exit {x[0]:.2f} -> {pnl} (all three resolvers)")
    # live sizing through the real gatekeeper (MockMT5 XAUUSD and EURUSD contract specs)
    from conftest import WIN, Rig, at                    # noqa: PLC0415
    from msle.mock_mt5 import MockMT5                     # noqa: PLC0415
    now = at(WIN, "09:00")
    rig = Rig()
    rig.warm(now)
    v = rig.gk.check(rig.intent(now, sl=5.0, tp=10.0, atr=5.0), now).volume
    exp = np.floor(500 / (5.0 * 100 + 7) / 0.01 + 1e-9) * 0.01
    check(np.isclose(v, exp), "live XAUUSD sizing: 0.5% of 100k / (5.00 x 100 oz + $7) per lot",
          f"{v} lots (formula {500 / 507:.4f} -> {exp:.2f}); loss at stop {v * 507:.2f} USD")
    rig = Rig(mock=MockMT5(symbol="XAUUSD", point=1e-5, digits=5, contract=100_000.0),
              risk={"commission_per_lot": 5.0, "max_spread_points": 1e9})
    rig.warm(now, bid=1.10000, spread=0.00015)
    v = rig.gk.check(rig.intent(now, sl=0.0015, tp=0.003, atr=0.0015), now).volume
    exp = np.floor(500 / (0.0015 * 100_000 + 5) / 0.01 + 1e-9) * 0.01
    check(np.isclose(v, exp), "live EURUSD-spec sizing: 15 pip stop = $150/lot + $5",
          f"{v} lots (formula {500 / 155:.4f} -> {exp:.2f}); loss at stop {v * 155:.2f} USD")
    note("research sizing: ret = 0.5% x r_net / (1 + comm_r) is the gatekeeper's by_risk unrounded (no lot step). "
         "sl_slippage_mult 1.5 enters research only through the headroom cap min(risk, (eq - floor)/eq/1.5), "
         "which binds only after an intraday loss of > 1.25% (2% cap - 1.5 x 0.5%).")
    # how often the headroom cap actually shrank a research trade, on the locked session_orb events
    ev = build_events(m1s["XAUUSD"], cfg, load_session())
    L = dataclasses.replace(load_risk(), overall_loss_pct=100.0)
    taken, ret = simulate_account(ev["t0"], ev["t1"], ev["day"], ev["r_net"], ev["comm_r"],
                                  np.full(len(ev["t0"]), np.nan), L, 1.5)
    risk = ret * (1 + ev["comm_r"][taken]) / ev["r_net"][taken]
    print(f"    session_orb every signal: {taken.sum()} trades taken, {(risk < 0.005 - 1e-12).sum()} sized below 0.5% "
          f"by the headroom cap (min {risk.min():.4%})")
    # same-bar SL/TP: how many stop-outs also touched the target inside the exit bar
    A = m1_arrays(apply_spread_override(m1s["XAUUSD"], 0.25), 0.0)
    sl = ev["reason"] == SL
    j = np.searchsorted(A["ts"], ev["t1"][sl] - 60)
    s = ev["side"][sl]
    tp = ev["entry"][sl] + s * ev["sl_d"][sl] * (cfg["tp_atr"] / cfg["sl_atr"])
    both = np.where(s > 0, A["bid_h"][j] >= tp, A["ask_l"][j] <= tp)
    b = cfg["tp_atr"] / cfg["sl_atr"]
    up = both.sum() * (b + 1) / len(ev["r_net"])
    print(f"    session_orb: {both.sum()} of {sl.sum()} stop-outs had the target inside the same M1 bar "
          f"({both.sum() / len(ev['r_net']):.2%} of {len(ev['r_net'])} trades); scoring all of them as TP would add at "
          f"most {up:+.4f}R per trade (EV {ev['r_net'].mean():+.4f}R)")
    return ev


# ---- 3 -------------------------------------------------------------------------------------
def section3(m1s):
    head("3. BAR TIMESTAMPS AND CLOCKS")
    p = DATA / "raw" / "EURUSD" / "2020" / "01" / "07" / "BID_m1.bi5"
    raw = np.frombuffer(lzma.decompress(p.read_bytes()), np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"),
                                                                     ("l", ">i4"), ("h", ">i4"), ("v", ">f4")]))
    check(raw["t"][0] == 0 and raw["t"][-1] == 86340 and len(raw) == 1440,
          "Dukascopy candle t = seconds from 00:00 UTC, first 0, last 86340: bars are labelled by OPEN time",
          f"{len(raw)} candles, t {raw['t'][0]}..{raw['t'][-1]} -> bar 08:00 covers [08:00:00, 08:01:00)")
    m1 = m1s["EURUSD"].filter(pl.col("ts").dt.date() == date(2020, 1, 7))
    bar = m1.filter(pl.col("ts") == datetime(2020, 1, 7, 8, tzinfo=UTC))
    check(np.isclose(bar["bid_o"][0], raw["o"][480] / 1e5), "parquet 08:00 bar == raw candle at t = 28800",
          f"bid_o {bar['bid_o'][0]} vs {raw['o'][480] / 1e5}")
    b15 = to_bars(apply_spread_override(m1, 0.0), 15)
    i = np.flatnonzero(b15["ts"] == int(datetime(2020, 1, 7, 8, tzinfo=UTC).timestamp()))[0]
    mm = m1.filter((pl.col("ts") >= datetime(2020, 1, 7, 8, tzinfo=UTC)) & (pl.col("ts") < datetime(2020, 1, 7, 8, 15, tzinfo=UTC)))
    check(b15["h"][i] == mm["bid_h"].max() and b15["o"][i] == mm["bid_o"][0] and b15["c"][i] == mm["bid_c"][-1],
          "to_bars: 15M bar '08:00' = M1 08:00..08:14 (left-closed, left-labelled)",
          f"{mm.height} M1 bars, o {b15['o'][i]} c {b15['c'][i]}")
    note("signals use a bar's close (ts + tf); entries are the first M1 bar with ts >= that close, at its open: "
         "the 08:00 15M bar's signal fills at the 08:15:00 M1 open (no look-ahead, no bar skipped)")
    # hourly ATR must not see the current hour before it closes
    ts = np.arange(0, 3 * 3600, 900, dtype=np.int64)
    h = np.ones(len(ts)) * 2.0
    h[-1] = 50.0
    a = hourly_atr(ts, h, np.ones(len(ts)), np.ones(len(ts)) * 1.5, 15, n=1)
    check(a[-2] == 1.0 and a[-1] == 49.0, "hourly_atr: a bar sees its own hour only when it closes the hour",
          f"ATR at 02:30 bar = {a[-2]}, at 02:45 bar (closes 03:00) = {a[-1]}")
    s = load_session()
    print("\n  date        clock                              local       UTC      UTC offset (London / NY)")
    for d in (date(2024, 1, 17), date(2024, 3, 20), date(2024, 7, 17)):
        dd = np.array([np.datetime64(d)])
        rows = [("Asian range start (XAU, UTC)", UTC, 0), ("Asian range end (XAU, UTC)", UTC, 420),
                ("Asian range start (EUR, London)", LON, 0), ("Asian range end (EUR, London)", LON, 420),
                ("London open", LON, 480), ("ECB fix 14:15 CET", CET, 855), ("pre-ECB exit 13:15 London", LON, 795),
                ("NY open 09:30 ET", NY, 570), ("COMEX close 13:30 ET", NY, 810), ("WM/Reuters fix 16:00 London", LON, 960),
                ("EOD flatten 16:50 NY", NY, 1010), ("rollover 17:00 NY", NY, 1020), ("engine hard flatten", UTC, 1230)]
        for name, tz, mins in rows:
            t = rs.at(dd, mins, tz)[0]
            u = datetime.fromtimestamp(int(t), UTC)
            loc = u.astimezone(tz)
            same = loc.hour * 60 + loc.minute == mins
            print(f"  {d}  {name:34s} {loc:%H:%M} {loc.tzname():5s} {u:%H:%M}    "
                  f"{u.astimezone(LON).utcoffset().total_seconds() / 3600:+.0f} / {u.astimezone(NY).utcoffset().total_seconds() / 3600:+.0f}"
                  + ("" if same else "   <-- MISMATCH"))
            RESULTS.append((same, f"{d} {name}"))
        t_ecb, t_1315 = rs.at(dd, 855, CET)[0], rs.at(dd, 795, LON)[0]
        check(t_ecb == t_1315, f"{d}: 14:15 CET == 13:15 London", fmt_ts(t_ecb))
        t_fl = deadline_ny(int(rs.at(dd, 600, LON)[0]), False)
        check(t_fl == rs.at(dd, 1010, NY)[0], f"{d}: deadline_ny = 16:50 New York", fmt_ts(t_fl))
        sess = [datetime.fromtimestamp(int(rs.at(dd, mm, LON)[0]), UTC) for mm in (479, 480, 659, 660)]
        check([in_session(x, s) for x in sess] == [False, True, True, False],
              f"{d}: session window 08:00-11:00 London", ", ".join(f"{x:%H:%M}Z" for x in sess))
        roll = at_time(datetime.fromtimestamp(int(rs.at(dd, 600, NY)[0]), UTC), NY, s.rollover_time)
        check(in_rollover(roll, s), f"{d}: rollover blackout at 17:00 NY = {roll.astimezone(UTC):%H:%M}Z")
    note("2024-03-20: US on EDT (UTC-4), UK still GMT: NY open 13:30Z, 16:50 NY = 20:50Z (after the engine's 20:30Z "
         "hard flatten), London-NY gap 4h instead of 5h. Every research clock is computed per date in its own zone.")


# ---- 4 -------------------------------------------------------------------------------------
def ledger(sym, label, tr, A, m1, want_side, want_reason):
    spread, comm_px = rs.COST[sym]
    contract = 100.0 if sym == "XAUUSD" else 100_000.0
    e_px, x_px, t_in, t_out = rs.resolve(tr["t"], tr["side"], tr["stop_d"], tr["tgt_r"], tr["deadline"], tr["limit"],
                                         tr["fill_by"], A["ts"], A["bid_o"], A["bid_h"], A["bid_l"], A["bid_o"] + spread,
                                         A["bid_h"] + spread, A["bid_l"] + spread)
    for i in np.flatnonzero(np.isfinite(e_px)):
        ref = tr["limit"][i] if np.isfinite(tr["limit"][i]) else e_px[i]
        s = tr["side"][i]
        stop, tgt = ref - s * tr["stop_d"][i], ref + s * tr["tgt_r"][i] * tr["stop_d"][i]
        jd = min(np.searchsorted(A["ts"], t_out[i]), len(A["ts"]) - 1)
        at_open = A["ts"][jd] == t_out[i] and np.isclose(x_px[i], A["bid_o"][jd] + (spread if s < 0 else 0.0))
        reason = "TIME" if t_out[i] >= tr["deadline"][i] and at_open else ("SL" if np.isclose(x_px[i], stop) or (x_px[i] - stop) * s < 0
                                                               else "TP")
        if s == want_side and reason == want_reason:
            break
    else:
        print(f"  no {want_reason} {want_side:+d} trade in {label}")
        return
    s = int(tr["side"][i])
    ts = A["ts"]
    jin = np.searchsorted(ts, t_in[i])
    jout = np.searchsorted(ts, t_out[i] if reason == "TIME" else t_out[i] - 60)
    risk_usd = 100_000 * 0.005
    lots = np.floor(risk_usd / (tr["stop_d"][i] * contract + comm_px * contract) / 0.01 + 1e-9) * 0.01
    entry_bid = e_px[i] if s < 0 else e_px[i] - spread
    exit_bid = x_px[i] if s > 0 else x_px[i] - spread
    gross = (exit_bid - entry_bid) * s * contract * lots
    spread_usd = spread * contract * lots
    comm_usd = comm_px * contract * lots
    fill_pnl = (x_px[i] - e_px[i]) * s * contract * lots
    net = fill_pnl - comm_usd
    net_r = net / (tr["stop_d"][i] * contract * lots)
    r_research = (x_px[i] - e_px[i]) * s / tr["stop_d"][i] - comm_px / tr["stop_d"][i]
    f = (lambda v: f"{v:.6f}") if sym == "EURUSD" else (lambda v: f"{v:.2f}")
    print(f"\n  {label}: {sym} {'LONG' if s > 0 else 'SHORT'}, exit {reason}")
    sig_t = int(tr["t"][i])
    js = np.searchsorted(ts, sig_t) - 1
    print(f"    signal time       {fmt_ts(sig_t)} UTC; last M1 bar before it {fmt_ts(ts[js])}: bid O/H/L/C "
          f"{f(A['bid_o'][js])} / {f(A['bid_h'][js])} / {f(A['bid_l'][js])} / {f(A['bid_c'][js])}")
    print(f"    entry bar         {fmt_ts(ts[jin])} bid O {f(A['bid_o'][jin])} ask O {f(A['bid_o'][jin] + spread)}  -> "
          f"{'buy at ask' if s > 0 else 'sell at bid'} {f(e_px[i])}"
          + (f" (limit {f(tr['limit'][i])})" if np.isfinite(tr["limit"][i]) else ""))
    print(f"    stop / target     {f(stop)} / {f(tgt) if tr['tgt_r'][i] > 0 else 'none'}  (stop distance "
          f"{f(tr['stop_d'][i])}; deadline {fmt_ts(tr['deadline'][i])})")
    print(f"    lot size          0.5% x 100,000 = 500 USD / ({f(tr['stop_d'][i])} x {contract:,.0f} + "
          f"{comm_px * contract:g}) = {risk_usd / (tr['stop_d'][i] * contract + comm_px * contract):.4f} -> {lots:.2f} lots")
    print(f"    exit bar          {fmt_ts(ts[jout])} bid O/H/L {f(A['bid_o'][jout])} / {f(A['bid_h'][jout])} / "
          f"{f(A['bid_l'][jout])}, ask = bid + {f(spread)}  -> {'sell at bid' if s > 0 else 'buy at ask'} {f(x_px[i])}")
    print(f"    gross PnL (bid to bid)  ({f(exit_bid)} - {f(entry_bid)}) x {s:+d} x {contract:,.0f} x {lots:.2f} = {gross:+.2f} USD")
    print(f"    spread cost             {f(spread)} x {contract:,.0f} x {lots:.2f} = {spread_usd:.2f} USD (once)")
    print(f"    commission              {comm_px * contract:g} x {lots:.2f} = {comm_usd:.2f} USD")
    print(f"    net PnL                 {gross:+.2f} - {spread_usd:.2f} - {comm_usd:.2f} = {net:+.2f} USD "
          f"(fills: ({f(x_px[i])} - {f(e_px[i])}) x {s:+d} x {contract:,.0f} x {lots:.2f} - {comm_usd:.2f} = "
          f"{fill_pnl - comm_usd:+.2f})")
    print(f"    net R                   {net:+.2f} / ({f(tr['stop_d'][i])} x {contract:,.0f} x {lots:.2f}) = {net_r:+.4f}R")
    check(np.isclose(net_r, r_research) and np.isclose(gross - spread_usd - comm_usd, net),
          f"ledger {label}: hand arithmetic == research r_net", f"{net_r:+.6f} vs {r_research:+.6f}")


def section4(rows, m1s):
    head("4. FIVE HAND-VERIFIABLE TRADES (equity 100,000, 0.5% risk, lots floored to 0.01)")
    for key, want_side, want_reason in (("xau_asian_brk_4h / 07-10 UTC, 4H EMA50", 1, "SL"),
                                        ("xau_asian_brk_4h / 07-10 UTC, 4H EMA50", -1, "TIME"),
                                        ("eur_asian_sweep_fvg / 07-10 L, target 2.0R", -1, "TP"),
                                        ("eur_london_fix_w / leg B long 16:00 L-17:00 NY", 1, "SL"),
                                        ("eur_london_fix_w / leg B' long 16:00-17:00 L", 1, "TIME")):
        sym, tr, A = rows[key]
        ledger(sym, key, tr, A, m1s[sym], want_side, want_reason)


# ---- 5 -------------------------------------------------------------------------------------
def section5(m1s):
    head("5. CONFIG AND DATA INTEGRITY")
    cfg = json.loads((ROOT / "config" / "research.json").read_text())
    print("  config/research.json defaults: " + ", ".join(
        f"{k}={cfg[k]}" for k in ("trigger", "timeframe", "sl_atr", "tp_atr", "max_hold_min", "spread_floor",
                                  "spread_override", "commission_per_lot", "model", "threshold", "exclude_features")))
    note("these defaults (displacement trigger, SL/TP 1.5/2.25) are stale; every 2020-2024 script overrides them "
         "(locked_eval via to_cfg, report/runner screens use their own constants). Only walk_forward.py's own CLI "
         "still runs them.")
    check(cfg["exclude_features"] == ["spread_atr"], "exclude_features default = ['spread_atr'] only",
          str(cfg["exclude_features"]))
    lc = locked_config()
    check(lc["exclude_features"] == [] and lc["spread_override"] == 0.25,
          "locked_eval keeps its locked setup (spread_atr included, spread 0.25)")
    risk = json.loads((ROOT / "config" / "risk_limits.json").read_text())
    print(f"  config/risk_limits.json: symbol {risk['symbol']}, risk {risk['risk_per_trade_pct']}%, daily "
          f"{risk['daily_loss_pct']}%, overall {risk['overall_loss_pct']}%, kelly {risk['kelly_fraction']}, "
          f"max_spread_points {risk['max_spread_points']}, commission {risk['commission_per_lot']}")
    src = {p.name: p.read_text() for p in (ROOT / "research").glob("*.py")}
    floors = {n: ("overall_loss_pct=100.0" in t) for n, t in src.items() if "simulate_account(" in t and n != "backtest.py"}
    for n, ok in sorted(floors.items()):
        if n == "walk_forward.py":
            note("walk_forward.py run()/CLI uses load_risk() as is: 8% floor ON and quarter-Kelly on meta trades "
                 "(the legacy 2025 single-run tool; no 2020-2024 verdict came from it)")
        else:
            check(ok, f"{n}: 8% overall floor switched off in research sims")
    note("risk_limits.json and session_xauusd.json are XAUUSD-only (symbol, max_spread_points 35 = 0.35 USD, "
         "London windows): EURUSD / NAS100 live trading needs per-symbol configs")
    note("XAUUSD and EURUSD 2020-2024 are bid-only: the 0.25 / 0.15-pip spread is a constant assumption, wider "
         "real spreads around the 17:00 NY rollover (00:00 UTC Asian-drift entries) are NOT modelled")
    for sym, m1 in m1s.items():
        print(f"\n  {sym}:")
        for y in range(2020, 2025):
            d = m1.filter(pl.col("ts").dt.year() == y)
            ts = d["ts"].dt.epoch("s").to_numpy()
            o, h, l, c = (d[f"bid_{x}"].to_numpy() for x in "ohlc")
            bad = int(((h < l) | (o > h) | (o < l) | (c > h) | (c < l)).sum())
            nonpos = int(((l <= 0) | ~np.isfinite(l) | ~np.isfinite(h)).sum())
            dup = int(len(ts) - len(np.unique(ts)))
            srt = bool((np.diff(ts) > 0).all())
            lr = np.abs(np.diff(np.log(c)))
            contig = np.diff(ts) == 60
            med = np.median(lr[contig])
            spikes = np.flatnonzero(contig & (lr > 50 * med))
            gaps = np.diff(ts)
            wd = (((ts[:-1] // 86400) + 3) % 7 < 5)
            long_gap = int(((gaps > 300) & (gaps < 6 * 3600) & wd).sum())
            per_day = np.bincount(np.unique(ts // 86400, return_inverse=True)[1])
            spread_null = d["ask_c"].null_count()
            ok = bad == 0 and nonpos == 0 and dup == 0 and srt
            check(ok, f"{sym} {y}: {len(ts):,} bars, OHLC-inconsistent {bad}, non-positive/NaN {nonpos}, duplicate {dup}, "
                      f"sorted {srt}")
            top = np.argsort(lr[spikes])[::-1][:2] if len(spikes) else []
            print(f"      1-min |log ret| > 50x median ({med * 1e4:.2f} bps): {len(spikes)}"
                  + "".join(f"; {fmt_ts(ts[spikes[t]])} {lr[spikes[t]] * 1e4:.0f} bps" for t in top)
                  + f" | intraday gaps 5 min-6 h on weekdays: {long_gap} | bars/day median {np.median(per_day):.0f}, "
                    f"days < 1000 bars {int((per_day < 1000).sum())} | ask null {spread_null:,} (bid-only)")


def main():
    m1s = {s: load(s) for s in ("XAUUSD", "EURUSD")}
    rows = {}
    for sym, build in (("XAUUSD", rs.xau_rows), ("EURUSD", rs.eur_rows)):
        A = rs.arrays(apply_spread_override(m1s[sym], 0.0))
        for strat, var, s, tr in build(A, apply_spread_override(m1s[sym], 0.0)):
            rows[f"{strat} / {var}"] = (s, tr, A)
    section1(m1s, rows)
    section2(m1s)
    section3(m1s)
    section4(rows, m1s)
    section5(m1s)
    fails = [w for ok, w in RESULTS if not ok]
    head(f"SUMMARY: {len(RESULTS) - len(fails)} PASS, {len(fails)} FAIL")
    for w in fails:
        print("  FAIL:", w)


if __name__ == "__main__":
    main()
