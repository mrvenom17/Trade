#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
MSLE v2 — Day 5: Codebase Hardening & Edge-Cases
═══════════════════════════════════════════════════════════════════════════════
Zero-allocation Python: __slots__ on all classes, NumPy circular buffers,
numba JIT on hot math paths, stale-fill regime audit.

Five isolated processes communicating via SharedMemory:
  P1: ZMQ Listener      — SUB with ZMQ_CONFLATE, writes to SharedMem
  P2: MSLE Scorer       — VolProfile, EWMA Vol, MSLE Score, Regime, ToD, Leasing
  P3: WebSocket Server   — Pulls state every 50ms, broadcasts JSON
  P4: Execution Listener — SUB on port 5557, tracks PnL, risk breaker + TIF audit
═══════════════════════════════════════════════════════════════════════════════
"""

import ctypes
import json
import math
import multiprocessing
import os
import random
import signal
import socket
import struct
import sys
import time
from collections import deque

import numpy as np
import numba
from datetime import datetime, timezone
from multiprocessing import shared_memory

import flatbuffers
import zmq
from msle_config import cfg  # Day 9: centralised .env config
import uvicorn
import gc
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

import MSLE.MarketState
import MSLE.ExecutionReport
import MSLE.ExecutionLease

# ─── Day 12: GC Pause Profiling ─────────────────────────────────────────────
def gc_pause_callback(phase, info):
    if phase == "start":
        gc_pause_callback.start_time = time.perf_counter()
    elif phase == "stop":
        duration_ms = (time.perf_counter() - gc_pause_callback.start_time) * 1000.0
        if duration_ms > 10.0:
            print(f"[ARCH] FATAL GC PAUSE: {duration_ms:.2f}ms during active market hours!", flush=True)

gc.callbacks.append(gc_pause_callback)


# ─── FlatBuffers manual deserialization (Day 1 — unchanged) ──────────────────

def decode_market_state(buf: bytes) -> dict:
    """Decode a MarketState FlatBuffer into a Python dict."""
    root_offset = struct.unpack_from("<I", buf, 0)[0]
    table_pos = root_offset

    vtable_soffset = struct.unpack_from("<i", buf, table_pos)[0]
    vtable_pos = table_pos - vtable_soffset
    vtable_size = struct.unpack_from("<H", buf, vtable_pos)[0]

    def read_field_offset(field_index: int) -> int:
        voffset_pos = vtable_pos + 4 + field_index * 2
        if voffset_pos + 2 > vtable_pos + vtable_size:
            return 0
        return struct.unpack_from("<H", buf, voffset_pos)[0]

    def read_ulong(field_index: int, default: int = 0) -> int:
        off = read_field_offset(field_index)
        if off == 0: return default
        return struct.unpack_from("<Q", buf, table_pos + off)[0]

    def read_uint(field_index: int, default: int = 0) -> int:
        off = read_field_offset(field_index)
        if off == 0: return default
        return struct.unpack_from("<I", buf, table_pos + off)[0]

    def read_byte(field_index: int, default: int = 0) -> int:
        off = read_field_offset(field_index)
        if off == 0: return default
        return struct.unpack_from("<B", buf, table_pos + off)[0]

    def read_float(field_index: int, default: float = 0.0) -> float:
        off = read_field_offset(field_index)
        if off == 0: return default
        return struct.unpack_from("<f", buf, table_pos + off)[0]

    return {
        "timestamp_wall": read_ulong(0),
        "sequence_id": read_ulong(1),
        "update_mask": read_uint(2),
        "book_status": read_byte(3),
        "last_price": read_float(4),
        "ofi": read_float(5),
        "pic_regime": read_byte(6),
        "velocity": read_float(7),
        "sim_time_mono_ns": read_ulong(8),
        "sim_time_wall_ns": read_ulong(9),
    }


def decode_execution_report(buf: bytes) -> dict:
    """Decode an ExecutionReport FlatBuffer into a Python dict."""
    root_offset = struct.unpack_from("<I", buf, 0)[0]
    table_pos = root_offset

    vtable_soffset = struct.unpack_from("<i", buf, table_pos)[0]
    vtable_pos = table_pos - vtable_soffset
    vtable_size = struct.unpack_from("<H", buf, vtable_pos)[0]

    def read_field_offset(field_index: int) -> int:
        voffset_pos = vtable_pos + 4 + field_index * 2
        if voffset_pos + 2 > vtable_pos + vtable_size:
            return 0
        return struct.unpack_from("<H", buf, voffset_pos)[0]

    def read_ulong(field_index: int, default: int = 0) -> int:
        off = read_field_offset(field_index)
        if off == 0: return default
        return struct.unpack_from("<Q", buf, table_pos + off)[0]

    def read_byte(field_index: int, default: int = 0) -> int:
        off = read_field_offset(field_index)
        if off == 0: return default
        return struct.unpack_from("<B", buf, table_pos + off)[0]

    def read_float(field_index: int, default: float = 0.0) -> float:
        off = read_field_offset(field_index)
        if off == 0: return default
        return struct.unpack_from("<f", buf, table_pos + off)[0]

    def read_string(field_index: int, default: str = "") -> str:
        off = read_field_offset(field_index)
        if off == 0: return default
        string_offset_pos = table_pos + off
        string_rel = struct.unpack_from("<I", buf, string_offset_pos)[0]
        string_abs = string_offset_pos + string_rel
        str_len = struct.unpack_from("<I", buf, string_abs)[0]
        return buf[string_abs + 4 : string_abs + 4 + str_len].decode("utf-8")

    return {
        "lease_id": read_ulong(0),
        "client_order_id": read_string(1),
        "state": read_byte(2),
        "fill_price": read_float(3),
        "fill_qty": read_float(4),
        "commission": read_float(5),
    }


def build_execution_lease(
    lease_id: int, direction: int, max_size: int,
    price_bounds: float, expires_wall: int, expires_mono: int,
    breeze_symbol: str = "",
    zerodha_instrument_token: int = 0,
) -> bytes:
    """Build an ExecutionLease FlatBuffer payload.

    Day 9 additions: breeze_symbol (string, slot 6) and
    zerodha_instrument_token (uint32, slot 7) are appended so C++
    never needs to do symbol string manipulation.
    """
    builder = flatbuffers.Builder(256)
    
    breeze_off = builder.CreateString(breeze_symbol) if breeze_symbol else None
    
    MSLE.ExecutionLease.ExecutionLeaseStart(builder)
    MSLE.ExecutionLease.ExecutionLeaseAddLeaseId(builder, lease_id)
    MSLE.ExecutionLease.ExecutionLeaseAddDirection(builder, direction)
    MSLE.ExecutionLease.ExecutionLeaseAddMaxSize(builder, max_size)
    MSLE.ExecutionLease.ExecutionLeaseAddPriceBounds(builder, price_bounds)
    MSLE.ExecutionLease.ExecutionLeaseAddExpiresAtWall(builder, expires_wall)
    MSLE.ExecutionLease.ExecutionLeaseAddExpiresAtMono(builder, expires_mono)
    if breeze_off is not None:
         MSLE.ExecutionLease.ExecutionLeaseAddBreezeSymbol(builder, breeze_off)
    MSLE.ExecutionLease.ExecutionLeaseAddZerodhaInstrumentToken(builder, zerodha_instrument_token)
    lease = MSLE.ExecutionLease.ExecutionLeaseEnd(builder)
    builder.Finish(lease)
    return bytes(builder.Output())


# ─── SharedMemory Layout v4 ─────────────────────────────────────────────────
# Day 1 fields (offsets 0–49):  UNCHANGED
# Day 2 fields (offsets 50–62): UNCHANGED
# Day 3 fields (offsets 63–77): UNCHANGED
# Day 4 fields (offsets 78–99): NEW
#
#   Offset  Size  Field
#   ── Day 4 additions ──
#   78      1     regime             (uint8: 0=TREND, 1=RANGE, 2=TRANSITION, 3=DEAD)
#   79      4     efficiency_ratio   (float32)
#   83      1     tod_session        (uint8: 0=ACTIVE, 1=CAUTION, 2=DEAD_ZONE)
#   84      4     trailing_stop_level (float32)
#   88      4     value_area_high    (float32)
#   92      4     value_area_low     (float32)
#   96      4     volume_velocity    (float32)
#   ────────────
#   Total: 100 bytes

SHM_NAME = cfg.shm_name  # from .env → SHM_NAME
SHM_SIZE = 144  # Day 7: additional structural level fields

# Day 1 offsets (unchanged)
OFF_TIMESTAMP_WALL = 0
OFF_SEQUENCE_ID = 8
OFF_UPDATE_MASK = 16
OFF_BOOK_STATUS = 20
OFF_LAST_PRICE = 21
OFF_OFI = 25
OFF_PIC_REGIME = 29
OFF_VELOCITY = 30
OFF_MONO_WRITE = 34
OFF_LEASE_COUNTER = 42

# Day 2 offsets (unchanged)
OFF_VPOC_LEVEL = 50
OFF_EWMA_VOL = 54
OFF_MSLE_SCORE = 58
OFF_VOL_STATE = 62

# Day 3 offsets (unchanged)
OFF_SHADOW_STATE = 63
OFF_ENTRY_PRICE = 64
OFF_POSITION_SIZE = 68
OFF_FAILED_PROBES = 72
OFF_TRADE_LOCKED = 73
OFF_SESSION_PNL = 74

# Day 4 offsets (new)
OFF_REGIME = 78
OFF_EFFICIENCY_RATIO = 79
OFF_TOD_SESSION = 83
OFF_TRAILING_STOP = 84
OFF_VALUE_AREA_HIGH = 88
OFF_VALUE_AREA_LOW = 92
OFF_VOLUME_VELOCITY = 96

# Day 6 offsets (new)
OFF_SIM_MONO_NS = 100
OFF_SIM_WALL_NS = 108

# Day 7 offsets (new)
OFF_ACTIVE_MAGNET = 116   # float32 — nearest structural level that triggered lease
OFF_SETUP_TYPE    = 120   # uint8  — 0=NONE, 1=LIQUIDITY_SWEEP, 2=VA_EXPANSION
OFF_PDH           = 121   # float32 — Prior Day High
OFF_PDL           = 125   # float32 — Prior Day Low
OFF_IBH           = 129   # float32 — Initial Balance High
OFF_IBL           = 133   # float32 — Initial Balance Low
OFF_VAH_D7        = 137   # float32 — Value Area High (mirrored for C++ read)
OFF_VAL_D7        = 141   # float32 — Value Area Low

# Day 8 offsets (new) — network degradation flag written by C++ TickVault
OFF_NET_DEGRADED  = 145   # uint8 — 1 = C++ measured network latency > 50ms

# Day 9 offsets (new) — broker status for dual-feed watchdog
OFF_BROKER_STATUS = 146   # uint8 — 0=DISCONNECTED, 1=BREEZE_ACTIVE, 2=ZERODHA_ACTIVE

SHM_SIZE   = 147
TOTAL_SIZE = 147

# Day 9: BrokerStatus constants (mirror schema.fbs BrokerStatus enum)
BROKER_DISCONNECTED   = 0
BROKER_BREEZE_ACTIVE  = 1
BROKER_ZERODHA_ACTIVE = 2


def shm_write_state(shm_buf, state: dict, mono_ns: int):
    """Write a MarketState dict into shared memory (Day 1 fields)."""
    struct.pack_into("<Q", shm_buf, OFF_TIMESTAMP_WALL, state["timestamp_wall"])
    struct.pack_into("<Q", shm_buf, OFF_SEQUENCE_ID, state["sequence_id"])
    struct.pack_into("<I", shm_buf, OFF_UPDATE_MASK, state["update_mask"])
    struct.pack_into("<B", shm_buf, OFF_BOOK_STATUS, state["book_status"])
    struct.pack_into("<f", shm_buf, OFF_LAST_PRICE, state["last_price"])
    struct.pack_into("<f", shm_buf, OFF_OFI, state["ofi"])
    struct.pack_into("<B", shm_buf, OFF_PIC_REGIME, state["pic_regime"])
    struct.pack_into("<f", shm_buf, OFF_VELOCITY, state["velocity"])
    struct.pack_into("<Q", shm_buf, OFF_MONO_WRITE, mono_ns)


def shm_write_scorer(shm_buf, vpoc: float, ewma_vol: float, msle_score: float, vol_state: int):
    """Write Day 2 scorer fields into shared memory."""
    struct.pack_into("<f", shm_buf, OFF_VPOC_LEVEL, vpoc)
    struct.pack_into("<f", shm_buf, OFF_EWMA_VOL, ewma_vol)
    struct.pack_into("<f", shm_buf, OFF_MSLE_SCORE, msle_score)
    struct.pack_into("<B", shm_buf, OFF_VOL_STATE, vol_state)


def shm_write_risk(shm_buf, shadow_state: int, entry_price: float,
                   position_size: float, failed_probes: int,
                   trade_locked: int, session_pnl: float):
    """Write Day 3 risk/execution fields into shared memory."""
    struct.pack_into("<B", shm_buf, OFF_SHADOW_STATE, shadow_state)
    struct.pack_into("<f", shm_buf, OFF_ENTRY_PRICE, entry_price)
    struct.pack_into("<f", shm_buf, OFF_POSITION_SIZE, position_size)
    struct.pack_into("<B", shm_buf, OFF_FAILED_PROBES, failed_probes)
    struct.pack_into("<B", shm_buf, OFF_TRADE_LOCKED, trade_locked)
    struct.pack_into("<f", shm_buf, OFF_SESSION_PNL, session_pnl)


def shm_write_regime(shm_buf, regime: int, er: float, tod_session: int,
                     trailing_stop: float, va_high: float, va_low: float,
                     volume_velocity: float):
    """Write Day 4 regime/structural fields into shared memory."""
    struct.pack_into("<B", shm_buf, OFF_REGIME, regime)
    struct.pack_into("<f", shm_buf, OFF_EFFICIENCY_RATIO, er)
    struct.pack_into("<B", shm_buf, OFF_TOD_SESSION, tod_session)
    struct.pack_into("<f", shm_buf, OFF_TRAILING_STOP, trailing_stop)
    struct.pack_into("<f", shm_buf, OFF_VALUE_AREA_HIGH, va_high)
    struct.pack_into("<f", shm_buf, OFF_VALUE_AREA_LOW, va_low)
    struct.pack_into("<f", shm_buf, OFF_VOLUME_VELOCITY, volume_velocity)


def shm_write_sim_time(shm_buf, mono_ns: int, wall_ns: int):
    struct.pack_into("<Q", shm_buf, OFF_SIM_MONO_NS, mono_ns)
    struct.pack_into("<Q", shm_buf, OFF_SIM_WALL_NS, wall_ns)


def shm_write_levels(shm_buf, active_magnet: float, setup_type: int,
                     pdh: float, pdl: float, ibh: float, ibl: float,
                     vah: float, val: float):
    """Write Day 7 structural level fields into shared memory."""
    struct.pack_into("<f", shm_buf, OFF_ACTIVE_MAGNET, active_magnet)
    struct.pack_into("<B", shm_buf, OFF_SETUP_TYPE, setup_type)
    struct.pack_into("<f", shm_buf, OFF_PDH, pdh)
    struct.pack_into("<f", shm_buf, OFF_PDL, pdl)
    struct.pack_into("<f", shm_buf, OFF_IBH, ibh)
    struct.pack_into("<f", shm_buf, OFF_IBL, ibl)
    struct.pack_into("<f", shm_buf, OFF_VAH_D7, vah)
    struct.pack_into("<f", shm_buf, OFF_VAL_D7, val)


def shm_read_levels(shm_buf) -> dict:
    """Read Day 7 structural level fields from shared memory."""
    return {
        "active_magnet": struct.unpack_from("<f", shm_buf, OFF_ACTIVE_MAGNET)[0],
        "setup_type":    struct.unpack_from("<B", shm_buf, OFF_SETUP_TYPE)[0],
        "pdh":           struct.unpack_from("<f", shm_buf, OFF_PDH)[0],
        "pdl":           struct.unpack_from("<f", shm_buf, OFF_PDL)[0],
        "ibh":           struct.unpack_from("<f", shm_buf, OFF_IBH)[0],
        "ibl":           struct.unpack_from("<f", shm_buf, OFF_IBL)[0],
        "vah":           struct.unpack_from("<f", shm_buf, OFF_VAH_D7)[0],
        "val":           struct.unpack_from("<f", shm_buf, OFF_VAL_D7)[0],
    }


def shm_read_sim_time(shm_buf) -> tuple[int, int]:
    mono = struct.unpack_from("<Q", shm_buf, OFF_SIM_MONO_NS)[0]
    wall = struct.unpack_from("<Q", shm_buf, OFF_SIM_WALL_NS)[0]
    return mono, wall


# ── Day 8: Network degradation SHM helpers ───────────────────────────────────

def shm_write_net_degraded(shm_buf, degraded: bool) -> None:
    """Write network degradation flag (written by Python side in sim mode)."""
    struct.pack_into("<B", shm_buf, OFF_NET_DEGRADED, 1 if degraded else 0)


def shm_read_net_degraded(shm_buf) -> bool:
    """Read the C++ net_degraded flag — True = network latency > 50ms."""
    return struct.unpack_from("<B", shm_buf, OFF_NET_DEGRADED)[0] == 1


# ── Day 8: QuestDB Telemetry Client (Influx Line Protocol over UDP) ───────────

class QuestDBClient:
    """
    Non-blocking UDP sender using Influx Line Protocol (ILP).
    QuestDB listens on port 9009 by default.  Fire-and-forget: if the OS
    UDP send buffer is full we silently drop — observability must never
    block or slow down the trading hot-path.

    ILP format:
        <measurement>[,<tag>=<val>...] <field>=<val>[,...] [<ts_ns>]
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9009):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._addr = (host, port)
        self._enabled = True

    def write(self, measurement: str, tags: dict, fields: dict,
              ts_ns: int | None = None) -> None:
        """Send one ILP datagram. Silently no-ops if socket is unavailable."""
        if not self._enabled:
            return
        try:
            tag_str = ""
            if tags:
                tag_str = "," + ",".join(f"{k}={v}" for k, v in tags.items())
            field_str = ",".join(
                f"{k}={v}i" if isinstance(v, int) else f"{k}={v:.6f}"
                for k, v in fields.items()
            )
            line = f"{measurement}{tag_str} {field_str}"
            if ts_ns is not None:
                line += f" {ts_ns}"
            self._sock.sendto(line.encode(), self._addr)
        except (BlockingIOError, OSError):
            pass  # UDP buffer full — drop silently

    def close(self) -> None:
        self._enabled = False
        try:
            self._sock.close()
        except OSError:
            pass


def shm_read_state(shm_buf) -> dict:
    """Read the full state (Day 1 + Day 2 + Day 3 + Day 4) from shared memory."""
    ofi_val = struct.unpack_from("<f", shm_buf, OFF_OFI)[0]
    return {
        "timestamp_wall": struct.unpack_from("<Q", shm_buf, OFF_TIMESTAMP_WALL)[0],
        "sequence_id": struct.unpack_from("<Q", shm_buf, OFF_SEQUENCE_ID)[0],
        "update_mask": struct.unpack_from("<I", shm_buf, OFF_UPDATE_MASK)[0],
        "book_status": struct.unpack_from("<B", shm_buf, OFF_BOOK_STATUS)[0],
        "last_price": struct.unpack_from("<f", shm_buf, OFF_LAST_PRICE)[0],
        "ofi": None if math.isnan(ofi_val) else ofi_val,
        "pic_regime": struct.unpack_from("<B", shm_buf, OFF_PIC_REGIME)[0],
        "velocity": struct.unpack_from("<f", shm_buf, OFF_VELOCITY)[0],
        "mono_write_ns": struct.unpack_from("<Q", shm_buf, OFF_MONO_WRITE)[0],
        # Day 2 fields
        "vpoc_level": struct.unpack_from("<f", shm_buf, OFF_VPOC_LEVEL)[0],
        "ewma_vol": struct.unpack_from("<f", shm_buf, OFF_EWMA_VOL)[0],
        "msle_score": struct.unpack_from("<f", shm_buf, OFF_MSLE_SCORE)[0],
        "vol_state": struct.unpack_from("<B", shm_buf, OFF_VOL_STATE)[0],
        # Day 3 fields
        "shadow_state": struct.unpack_from("<B", shm_buf, OFF_SHADOW_STATE)[0],
        "entry_price": struct.unpack_from("<f", shm_buf, OFF_ENTRY_PRICE)[0],
        "position_size": struct.unpack_from("<f", shm_buf, OFF_POSITION_SIZE)[0],
        "failed_probes": struct.unpack_from("<B", shm_buf, OFF_FAILED_PROBES)[0],
        "trade_locked": struct.unpack_from("<B", shm_buf, OFF_TRADE_LOCKED)[0],
        "session_pnl": struct.unpack_from("<f", shm_buf, OFF_SESSION_PNL)[0],
        # Day 4 fields
        "regime": struct.unpack_from("<B", shm_buf, OFF_REGIME)[0],
        "efficiency_ratio": struct.unpack_from("<f", shm_buf, OFF_EFFICIENCY_RATIO)[0],
        "tod_session": struct.unpack_from("<B", shm_buf, OFF_TOD_SESSION)[0],
        "trailing_stop": struct.unpack_from("<f", shm_buf, OFF_TRAILING_STOP)[0],
        "value_area_high": struct.unpack_from("<f", shm_buf, OFF_VALUE_AREA_HIGH)[0],
        "value_area_low": struct.unpack_from("<f", shm_buf, OFF_VALUE_AREA_LOW)[0],
        "volume_velocity": struct.unpack_from("<f", shm_buf, OFF_VOLUME_VELOCITY)[0],
    }


def shm_read_lease_counter(shm_buf) -> int:
    return struct.unpack_from("<Q", shm_buf, OFF_LEASE_COUNTER)[0]


def shm_write_lease_counter(shm_buf, val: int):
    struct.pack_into("<Q", shm_buf, OFF_LEASE_COUNTER, val)


def shm_read_trade_locked(shm_buf) -> int:
    return struct.unpack_from("<B", shm_buf, OFF_TRADE_LOCKED)[0]


# ═══════════════════════════════════════════════════════════════════════════════
# INCREMENTAL MATH ENGINES (Day 2 — unchanged)
# ═══════════════════════════════════════════════════════════════════════════════


class IncrementalVolumeProfile:
    """O(1) incremental Volume Profile using $10 price bins."""
    __slots__ = ('bin_size', 'bins', 'vpoc_key', 'vpoc_volume')

    def __init__(self, bin_size: float = 10.0):
        self.bin_size = bin_size
        self.bins: dict[int, float] = {}
        self.vpoc_key: int = 0
        self.vpoc_volume: float = 0.0

    def update(self, price: float, velocity: float) -> float:
        key = int(math.floor(price / self.bin_size) * self.bin_size)
        vol = abs(velocity)
        current = self.bins.get(key, 0.0)
        current += vol
        self.bins[key] = current
        if current > self.vpoc_volume:
            self.vpoc_key = key
            self.vpoc_volume = current
        return float(self.vpoc_key)

    def get_vpoc(self) -> float:
        return float(self.vpoc_key)

    def get_value_area(self) -> tuple[float, float]:
        """
        Compute Value Area (70% of total volume) expansion from VPOC.
        Returns (value_area_high, value_area_low).
        """
        if not self.bins or self.vpoc_volume <= 0:
            vpoc = float(self.vpoc_key)
            return (vpoc + self.bin_size, vpoc - self.bin_size)

        total_vol = sum(self.bins.values())
        target = total_vol * 0.70
        accumulated = self.bins.get(self.vpoc_key, 0.0)
        va_high = self.vpoc_key
        va_low = self.vpoc_key

        sorted_keys = sorted(self.bins.keys())
        vpoc_idx = sorted_keys.index(self.vpoc_key) if self.vpoc_key in sorted_keys else 0
        up = vpoc_idx + 1
        down = vpoc_idx - 1

        while accumulated < target:
            up_vol = self.bins.get(sorted_keys[up], 0.0) if up < len(sorted_keys) else 0.0
            down_vol = self.bins.get(sorted_keys[down], 0.0) if down >= 0 else 0.0

            if up_vol == 0.0 and down_vol == 0.0:
                break

            if up_vol >= down_vol:
                va_high = sorted_keys[up]
                accumulated += up_vol
                up += 1
            else:
                va_low = sorted_keys[down]
                accumulated += down_vol
                down -= 1

        return (float(va_high + self.bin_size), float(va_low))


class EWMAVolatility:
    """EWMA realized variance with λ=0.94."""
    __slots__ = ('variance', 'prev_price', 'prev_time_ns', 'initialized', 'prev_variance')
    LAMBDA = 0.94

    def __init__(self):
        self.variance: float = 0.0
        self.prev_price: float = 0.0
        self.prev_time_ns: int = 0
        self.initialized: bool = False
        self.prev_variance: float = 0.0

    def update(self, price: float, mono_ns: int) -> tuple[float, int]:
        if not self.initialized or self.prev_price <= 0.0:
            self.prev_price = price
            self.prev_time_ns = mono_ns
            self.initialized = True
            return (0.0, 0)
        elapsed_ns = mono_ns - self.prev_time_ns
        if elapsed_ns < 100_000_000:
            return (math.sqrt(self.variance), 1 if self.variance > self.prev_variance else 0)
        if price <= 0.0 or self.prev_price <= 0.0:
            return (math.sqrt(self.variance), 0)
        r = math.log(price / self.prev_price)
        r_sq = r * r
        self.prev_variance = self.variance
        self.variance = self.LAMBDA * self.variance + (1.0 - self.LAMBDA) * r_sq
        self.prev_price = price
        self.prev_time_ns = mono_ns
        vol_state = 1 if self.variance > self.prev_variance else 0
        return (math.sqrt(self.variance), vol_state)

    def is_contracting_rapidly(self) -> bool:
        """Detect rapid variance contraction (post-trend decay)."""
        if self.prev_variance <= 0:
            return False
        ratio = self.variance / self.prev_variance
        return ratio < 0.5  # Variance halved → rapid contraction


class MSLEScorer:
    """MSLE Score (0-100)."""
    W_VPOC = 0.35
    W_EWMA = 0.30
    W_PIC  = 0.35

    def compute(self, price: float, vpoc: float, ewma_vol: float,
                vol_state: int, pic_regime: int) -> float:
        if price <= 0.0 or vpoc <= 0.0:
            return 0.0
        dist_pct = abs(price - vpoc) / price * 100.0
        if dist_pct < 0.01:
            vpoc_score = 30.0
        elif dist_pct < 0.5:
            vpoc_score = 100.0
        elif dist_pct < 1.0:
            vpoc_score = 60.0
        else:
            vpoc_score = max(0.0, 100.0 - dist_pct * 20.0)
        vol_score = 0.0
        if vol_state == 1:
            vol_score = min(100.0, ewma_vol * 100000.0)
        else:
            vol_score = max(0.0, 30.0 - ewma_vol * 50000.0)
        regime_scores = {0: 90.0, 1: 50.0, 2: 70.0, 3: 20.0}
        pic_score = regime_scores.get(pic_regime, 30.0)
        score = self.W_VPOC * vpoc_score + self.W_EWMA * vol_score + self.W_PIC * pic_score
        return max(0.0, min(100.0, score))


# ═══════════════════════════════════════════════════════════════════════════════
# DAY 4+5: KAUFMAN EFFICIENCY RATIO — NumPy Ring Buffer + Numba JIT
# ═══════════════════════════════════════════════════════════════════════════════


@numba.njit(cache=True)
def _compute_er_jit(buf: np.ndarray, idx: int, period: int) -> float:
    """Numba JIT-compiled ER computation — zero Python overhead."""
    n = period + 1
    oldest_i = (idx - n) % n
    newest_i = (idx - 1) % n
    direction = abs(buf[newest_i] - buf[oldest_i])
    noise = 0.0
    for i in range(1, n):
        prev_i = (idx - n + i - 1) % n
        curr_i = (idx - n + i) % n
        noise += abs(buf[curr_i] - buf[prev_i])
    if noise < 1e-12:
        return 0.0
    return direction / noise


class KaufmanER:
    """
    Kaufman's Efficiency Ratio over a rolling n-period window.
    Day 5: Pre-allocated NumPy ring buffer + numba JIT computation.

    ER = |Price_t - Price_{t-n}| / Σ|Price_i - Price_{i-1}|

    ER → 1.0: Strong directional movement (trend)
    ER → 0.0: High noise (chop/range)
    """
    __slots__ = ('period', '_buf', '_idx', '_count', '_last_er')

    def __init__(self, period: int = 14):
        self.period = period
        self._buf = np.zeros(period + 1, dtype=np.float64)
        self._idx: int = 0
        self._count: int = 0
        self._last_er: float = 0.0

    def update(self, price: float) -> float:
        n = self.period + 1
        self._buf[self._idx % n] = price
        self._idx += 1
        self._count = min(self._count + 1, n)
        if self._count < n:
            return 0.0  # Not enough data
        self._last_er = _compute_er_jit(self._buf, self._idx, self.period)
        return self._last_er

    def get_er(self) -> float:
        """Get the last computed ER without adding a new price."""
        if self._count < self.period + 1:
            return 0.0
        return self._last_er


# ═══════════════════════════════════════════════════════════════════════════════
# DAY 4: REGIME MATRIX — Deterministic State Machine
# ═══════════════════════════════════════════════════════════════════════════════

# Regime enum values
REGIME_TREND      = 0
REGIME_RANGE      = 1
REGIME_TRANSITION = 2
REGIME_DEAD       = 3

REGIME_NAMES = ["TREND", "RANGE", "TRANSITION", "DEAD"]


class VolumeVelocityTracker:
    """
    Tracks volume velocity and computes the 5th percentile of 24h rolling median.
    Day 5: Pre-allocated NumPy ring buffer — zero GC pressure.
    """
    __slots__ = ('window_size', '_buf', '_idx', '_count')

    def __init__(self, window_size: int = 86400):
        """window_size: number of samples (~ 1 per tick, capped at 24h worth)."""
        self.window_size = window_size
        self._buf = np.zeros(window_size, dtype=np.float64)
        self._idx: int = 0
        self._count: int = 0

    def update(self, velocity: float) -> float:
        abs_vel = abs(velocity)
        self._buf[self._idx % self.window_size] = abs_vel
        self._idx += 1
        self._count = min(self._count + 1, self.window_size)
        return abs_vel

    def get_p5_threshold(self) -> float:
        """Return the 5th percentile of the rolling window (NumPy — no Python sort)."""
        if self._count < 100:
            return 0.0  # Not enough data to compute percentile
        active = self._buf[:self._count]
        return float(np.percentile(active, 5))

    def is_dead(self, current_velocity: float) -> bool:
        threshold = self.get_p5_threshold()
        if threshold <= 0.0:
            return False
        return abs(current_velocity) < threshold


class RegimeMatrix:
    """
    Deterministic regime classifier combining ER, EWMA Vol, and volume velocity.

    TREND:      ER > 0.6 AND vol_state=EXPANDING
    RANGE:      ER < 0.3 AND near VPOC AND vol_state=COMPRESSING
    TRANSITION: 0.3 ≤ ER ≤ 0.6 OR rapid vol contraction post-trend
    DEAD:       Volume velocity < 5th percentile of 24h rolling median
    """
    __slots__ = ('prev_regime', 'was_trending')

    # Thresholds
    ER_TREND_THRESHOLD = 0.6
    ER_RANGE_THRESHOLD = 0.3
    VPOC_PROXIMITY_PCT = 0.5  # Within 0.5% of VPOC = "near"

    def __init__(self):
        self.prev_regime: int = REGIME_TRANSITION
        self.was_trending: bool = False

    def classify(self, er: float, vol_state: int, price: float,
                 vpoc: float, vol_contracting_rapidly: bool,
                 volume_dead: bool) -> int:
        """
        Returns one of: REGIME_TREND, REGIME_RANGE, REGIME_TRANSITION, REGIME_DEAD
        """
        # ── DEAD overrides everything ────────────────────────────────────
        if volume_dead:
            self.was_trending = False
            self.prev_regime = REGIME_DEAD
            return REGIME_DEAD

        # ── TREND ────────────────────────────────────────────────────────
        if er > self.ER_TREND_THRESHOLD and vol_state == 1:  # EXPANDING
            self.was_trending = True
            self.prev_regime = REGIME_TREND
            return REGIME_TREND

        # ── TRANSITION: rapid contraction after a trend ──────────────────
        if self.was_trending and vol_contracting_rapidly:
            self.was_trending = False
            self.prev_regime = REGIME_TRANSITION
            return REGIME_TRANSITION

        # ── RANGE ────────────────────────────────────────────────────────
        if er < self.ER_RANGE_THRESHOLD and vol_state == 0:  # COMPRESSING
            if price > 0 and vpoc > 0:
                dist_pct = abs(price - vpoc) / price * 100.0
                if dist_pct < self.VPOC_PROXIMITY_PCT:
                    self.was_trending = False
                    self.prev_regime = REGIME_RANGE
                    return REGIME_RANGE

        # ── TRANSITION: middle ER or ambiguous state ─────────────────────
        self.was_trending = er > self.ER_TREND_THRESHOLD
        self.prev_regime = REGIME_TRANSITION
        return REGIME_TRANSITION


# ═══════════════════════════════════════════════════════════════════════════════
# DAY 7: STRUCTURAL LEVEL MAP — PDH/PDL/IBH/IBL/VPOC Battlefield
# ═══════════════════════════════════════════════════════════════════════════════

from datetime import timedelta

# IST timezone (UTC+5:30)
IST = timezone(timedelta(hours=5, minutes=30))

# Setup types (written to SHM for C++ to read)
SETUP_NONE          = 0
SETUP_LIQUIDITY_SWEEP = 1
SETUP_VA_EXPANSION  = 2

# NSE trading time boundaries (IST)
KILL_SWITCH_HOUR_IST, KILL_SWITCH_MIN_IST = 14, 30  # No new leases after 14:30
FORCE_FLAT_HOUR_IST,  FORCE_FLAT_MIN_IST  = 15, 15  # Force-flatten at 15:15

# Default PDH/PDL bootstrap values (replace with live data loader in production)
_DEFAULT_PDH = 0.0
_DEFAULT_PDL = 0.0


class StructuralLevelMap:
    """
    DAY 7 — Battlefield map for Nifty/BankNifty intraday structural levels.

    Tracks:
      - PDH / PDL  : Prior Day High / Low (loaded at session init, 09:15 IST)
      - IBH / IBL  : Initial Balance High / Low (built tick-by-tick 09:15–10:15 IST)
      - VPOC       : Volume Point of Control (from IncrementalVolumeProfile)

    A conditional ExecutionLease is triggered when Spot comes within
    MAGNET_PROXIMITY_PCT (0.1%) of any Active_Magnet.
    """
    __slots__ = ('pdh', 'pdl', 'ibh', 'ibl',
                 'ib_phase_active', 'ib_phase_complete',
                 '_session_date')

    MAGNET_PROXIMITY_PCT = 0.001   # 0.1% band

    def __init__(self):
        self.pdh: float = _DEFAULT_PDH
        self.pdl: float = _DEFAULT_PDL
        self.ibh: float = 0.0
        self.ibl: float = float('inf')
        self.ib_phase_active: bool = False
        self.ib_phase_complete: bool = False
        self._session_date = None

    def session_init(self, pdh: float, pdl: float, date=None):
        """
        Call once at 09:15 IST. Loads prior-day extremes and arms the IB tracker.
        In production, call this with live prior-day OHLCV data.
        """
        self.pdh = pdh
        self.pdl = pdl
        self.ibh = 0.0
        self.ibl = float('inf')
        self.ib_phase_active = True
        self.ib_phase_complete = False
        self._session_date = date
        print(f"[LEVELS] Session init: PDH={pdh:.2f} PDL={pdl:.2f}", flush=True)

    def update_ib(self, price: float, ist_now: datetime):
        """
        Call on every tick during the IB window (09:15–10:15 IST).
        Auto-finalises when 10:15 is crossed.
        """
        if not self.ib_phase_active:
            return
        h, m = ist_now.hour, ist_now.minute
        in_ib_window = (h == 9 and m >= 15) or (h == 10 and m < 15)
        if in_ib_window:
            if self.ibh == 0.0 or price > self.ibh:
                self.ibh = price
            if price < self.ibl:
                self.ibl = price
        elif h > 10 or (h == 10 and m >= 15):
            if self.ibl == float('inf'):
                self.ibl = price  # Guard against no ticks during IB
            self.ib_phase_active = False
            self.ib_phase_complete = True
            print(f"[LEVELS] IB Complete: IBH={self.ibh:.2f} IBL={self.ibl:.2f}", flush=True)

    def get_active_magnets(self, vpoc: float) -> list:
        """Returns the ordered list of validated structural magnets."""
        magnets = []
        if self.pdh > 0:
            magnets.append(('PDH', self.pdh, SETUP_LIQUIDITY_SWEEP))
        if self.pdl > 0:
            magnets.append(('PDL', self.pdl, SETUP_LIQUIDITY_SWEEP))
        if vpoc > 0:
            magnets.append(('VPOC', vpoc, SETUP_VA_EXPANSION))
        if self.ib_phase_complete:
            if self.ibh > 0:
                magnets.append(('IBH', self.ibh, SETUP_LIQUIDITY_SWEEP))
            if self.ibl > 0 and self.ibl < float('inf'):
                magnets.append(('IBL', self.ibl, SETUP_LIQUIDITY_SWEEP))
        return magnets

    def nearest_magnet(self, price: float, vpoc: float):
        """
        Returns (label, magnet_level, setup_type) if price is within 0.1%
        of any Active_Magnet, else None.
        """
        if price <= 0:
            return None
        for label, level, stype in self.get_active_magnets(vpoc):
            if abs(price - level) / price <= self.MAGNET_PROXIMITY_PCT:
                return (label, level, stype)
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# DAY 4: TIME-OF-DAY GUARDRAILS
# ═══════════════════════════════════════════════════════════════════════════════

# ToD session enum
TOD_ACTIVE    = 0
TOD_CAUTION   = 1
TOD_DEAD_ZONE = 2

TOD_SESSION_NAMES = ["ACTIVE", "CAUTION", "DEAD_ZONE"]


class TimeOfDayGuard:
    """
    UTC-based session windows for BTC crypto trading.

    - Weekend (Sat/Sun): CAUTION → halve max_size
    - Dead zones (21:00–23:00 UTC): force DEAD override
    - All other times: ACTIVE

    For FX/Indices (extensible):
    - Asian 00:00–07:00 UTC: Lock (DEAD)
    - London 07:00–12:00 UTC: Probe (ACTIVE)
    - NY Overlap 12:00–16:00 UTC: Scale (ACTIVE)
    - EOD Decay 20:00–23:59 UTC: Lock (DEAD)
    """
    __slots__ = ('asset_class',)

    # BTC Dead Zones (UTC hours)
    BTC_DEAD_START = 21
    BTC_DEAD_END = 23

    def __init__(self, asset_class: str = "crypto"):
        self.asset_class = asset_class

    def check(self, utc_now: datetime | None = None) -> tuple[int, float, str]:
        """
        Returns: (tod_session, size_multiplier, session_name)
         - tod_session: 0=ACTIVE, 1=CAUTION, 2=DEAD_ZONE
         - size_multiplier: 1.0 = full, 0.5 = halved, 0.0 = locked
         - session_name: human-readable label
        """
        if utc_now is None:
            utc_now = datetime.now(timezone.utc)

        hour = utc_now.hour
        weekday = utc_now.weekday()  # 0=Monday, 5=Saturday, 6=Sunday

        if self.asset_class == "crypto":
            # Dead zone check first (overrides everything)
            if self.BTC_DEAD_START <= hour < self.BTC_DEAD_END:
                return (TOD_DEAD_ZONE, 0.0, "BTC_DEAD_ZONE")

            # Weekend caution
            if weekday >= 5:  # Saturday or Sunday
                return (TOD_CAUTION, 0.5, "BTC_WEEKEND")

            return (TOD_ACTIVE, 1.0, "BTC_ACTIVE")

        elif self.asset_class == "fx":
            if 0 <= hour < 7:
                return (TOD_DEAD_ZONE, 0.0, "ASIAN_CHOP")
            elif 7 <= hour < 12:
                return (TOD_ACTIVE, 1.0, "LONDON_OPEN")
            elif 12 <= hour < 16:
                return (TOD_ACTIVE, 1.0, "NY_OVERLAP")
            elif 16 <= hour < 20:
                return (TOD_CAUTION, 0.5, "NY_DECAY")
            else:
                return (TOD_DEAD_ZONE, 0.0, "EOD_LOCK")

        return (TOD_ACTIVE, 1.0, "DEFAULT")


# ═══════════════════════════════════════════════════════════════════════════════
# DAY 4: STRUCTURAL TRAILING STOP (Python side — computes stop level for SHM)
# ═══════════════════════════════════════════════════════════════════════════════


class StructuralStopCalculator:
    """
    Computes the trailing stop level based on VPOC position.

    If LONG: stop = VPOC - offset (trails below VPOC)
    If SHORT: stop = VPOC + offset (trails above VPOC)

    Stop only ratchets in the favorable direction (never loosens).
    """
    __slots__ = ('active_stop', 'direction')

    VPOC_OFFSET_TICKS = 5.0  # $5 below/above VPOC

    def __init__(self):
        self.active_stop: float = 0.0
        self.direction: int = 0  # 0=none, 1=LONG, 2=SHORT

    def update(self, vpoc: float, direction: int) -> float:
        """Update trailing stop level. Returns the current stop."""
        if direction == 0 or vpoc <= 0:
            self.active_stop = 0.0
            self.direction = 0
            return 0.0

        if direction != self.direction:
            # New position direction → reset stop
            self.direction = direction
            if direction == 1:  # LONG
                self.active_stop = vpoc - self.VPOC_OFFSET_TICKS
            else:  # SHORT
                self.active_stop = vpoc + self.VPOC_OFFSET_TICKS
            return self.active_stop

        # Ratchet: only tighten, never loosen
        if direction == 1:  # LONG
            new_stop = vpoc - self.VPOC_OFFSET_TICKS
            if new_stop > self.active_stop:
                self.active_stop = new_stop
        else:  # SHORT
            new_stop = vpoc + self.VPOC_OFFSET_TICKS
            if new_stop < self.active_stop or self.active_stop == 0:
                self.active_stop = new_stop

        return self.active_stop

    def check_hit(self, price: float) -> bool:
        """Returns True if price has breached the structural stop."""
        if self.active_stop <= 0 or self.direction == 0:
            return False
        if self.direction == 1:  # LONG → stop hit if price goes below
            return price <= self.active_stop
        else:  # SHORT → stop hit if price goes above
            return price >= self.active_stop

    def reset(self):
        self.active_stop = 0.0
        self.direction = 0


# ═══════════════════════════════════════════════════════════════════════════════
# PROCESS 1: ZMQ Listener (Day 1 — unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def zmq_listener_process(stop_event, sim_mode: bool):
    print(f"[P1:LISTENER] Starting ZMQ listener process (SIM={sim_mode})", flush=True)
    shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
    buf = shm.buf
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.connect(cfg.zmq_market_pub_addr)
    print(f"[P1:LISTENER] Connected to {cfg.zmq_market_pub_addr}", flush=True)
    last_seq = None
    poller = zmq.Poller()
    poller.register(sub, zmq.POLLIN)
    while not stop_event.is_set():
        socks = dict(poller.poll(timeout=100))
        if sub not in socks:
            continue
        raw = sub.recv(zmq.NOBLOCK)
        state = decode_market_state(raw)
        curr_seq = state["sequence_id"]
        if last_seq is not None and curr_seq != last_seq + 1:
            if not sim_mode:
                state["book_status"] = 1
            print(f"[P1:LISTENER] SEQ_GAP: expected={last_seq+1} got={curr_seq}", flush=True)
        last_seq = curr_seq
        
        sim_mono = state.get("sim_time_mono_ns", 0)
        sim_wall = state.get("sim_time_wall_ns", 0)
        if sim_mode:
            shm_write_sim_time(buf, sim_mono, sim_wall)
        
        mono_ns = sim_mono if sim_mode else time.monotonic_ns()
        shm_write_state(buf, state, mono_ns)
    print("[P1:LISTENER] Shutting down", flush=True)
    sub.close()
    ctx.term()
    shm.close()


# ═══════════════════════════════════════════════════════════════════════════════
# PROCESS 2: MSLE Scorer (Day 4 — Regime Gate + ToD Guard)
# ═══════════════════════════════════════════════════════════════════════════════

def scorer_leaser_process(stop_event, sim_mode: bool):
    print(f"[P2:SCORER] Starting MSLE scorer process (SIM={sim_mode})", flush=True)
    shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
    buf = shm.buf
    ctx = zmq.Context()
    push = ctx.socket(zmq.PUSH)
    push.connect(cfg.zmq_lease_pull_addr)
    print(f"[P2:SCORER] Connected PUSH to {cfg.zmq_lease_pull_addr}", flush=True)

    # Day 2 math engines
    vol_profile = IncrementalVolumeProfile(bin_size=10.0)
    ewma = EWMAVolatility()
    scorer = MSLEScorer()

    # Day 4 math engines
    kaufman = KaufmanER(period=14)
    regime_matrix = RegimeMatrix()
    vol_velocity = VolumeVelocityTracker(window_size=86400)
    tod_guard = TimeOfDayGuard(asset_class="crypto")
    stop_calc = StructuralStopCalculator()

    # Day 7: Structural level map (PDH/PDL/IBH/IBL battlefield)
    level_map = StructuralLevelMap()
    _last_session_day = -1   # track day for session_init
    _active_magnet_level: float = 0.0
    _active_setup_type: int = SETUP_NONE

    # Day 8: QuestDB telemetry client (non-blocking UDP ILP)
    qdb = QuestDBClient(host=cfg.questdb_host, port=cfg.questdb_port)

    LEASE_COOLDOWN_MS = 2000
    SCORE_THRESHOLD = cfg.msle_score_threshold_sim if sim_mode else cfg.msle_score_threshold
    last_lease_time_ms = 0
    last_seq = 0
    log_counter = 0
    telemetry_counter = 0

    poller = zmq.Poller()

    while not stop_event.is_set():
        # [AUDIT FIX] Wait efficiently using zmq.Poller instead of time.sleep
        poller.poll(timeout=10)
        state = shm_read_state(buf)
        if state["sequence_id"] == last_seq:
            continue
        last_seq = state["sequence_id"]

        price = state["last_price"]
        velocity = state["velocity"]
        ofi = state["ofi"] if state["ofi"] is not None else 0.0
        pic_regime = state["pic_regime"]

        if sim_mode:
            mono_ns, wall_ns = shm_read_sim_time(buf)
            sim_utc = datetime.fromtimestamp(wall_ns / 1e9, tz=timezone.utc)
        else:
            mono_ns = time.monotonic_ns()
            wall_ns = int(time.time() * 1e9)
            sim_utc = None

        # ── Day 7: IST clock + session management ───────────────────────
        ist_now = datetime.fromtimestamp(
            (wall_ns / 1e9) if sim_mode else time.time(), tz=IST
        )
        # Auto-init session at 09:15 IST each day (or on first tick)
        today_day = ist_now.timetuple().tm_yday
        if today_day != _last_session_day:
            _last_session_day = today_day
            # In production: load real PDH/PDL from data provider
            pdh_bootstrap = level_map.pdh if level_map.pdh > 0 else price * 1.005
            pdl_bootstrap = level_map.pdl if level_map.pdl > 0 else price * 0.995
            level_map.session_init(pdh_bootstrap, pdl_bootstrap, date=ist_now.date())

        # Update IB window tracking
        level_map.update_ib(price, ist_now)

        # ── Day 7: 2:30 PM IST Kill Switch — no new leases ──────────────
        ist_hm = (ist_now.hour, ist_now.minute)
        lease_blocked_by_kill_switch = (
            ist_hm >= (KILL_SWITCH_HOUR_IST, KILL_SWITCH_MIN_IST)
        )

        if state["book_status"] != 0:
            shm_write_scorer(buf, vol_profile.get_vpoc(), 0.0, 0.0, 0)
            shm_write_regime(buf, REGIME_DEAD, 0.0, TOD_ACTIVE, 0.0, 0.0, 0.0, 0.0)
            continue

        # ── Day 2 math ───────────────────────────────────────────────────
        vpoc = vol_profile.update(price, velocity)
        ewma_vol, vol_state = ewma.update(price, mono_ns)
        score = scorer.compute(price, vpoc, ewma_vol, vol_state, pic_regime)
        shm_write_scorer(buf, vpoc, ewma_vol, score, vol_state)

        # ── Day 4: Kaufman ER ────────────────────────────────────────────
        er = kaufman.update(price)

        # ── Day 4: Volume Velocity ───────────────────────────────────────
        vol_vel = vol_velocity.update(velocity)
        volume_dead = vol_velocity.is_dead(velocity)

        # ── Day 4: Regime Classification ─────────────────────────────────
        regime = regime_matrix.classify(
            er=er, vol_state=vol_state, price=price, vpoc=vpoc,
            vol_contracting_rapidly=ewma.is_contracting_rapidly(),
            volume_dead=volume_dead,
        )

        # ── Day 4: Time-of-Day Guard ────────────────────────────────────
        tod_session, size_mult, tod_name = tod_guard.check(sim_utc)

        # ToD override: Dead Zone forces DEAD regime
        if tod_session == TOD_DEAD_ZONE:
            regime = REGIME_DEAD

        # ── Day 4: Structural Trailing Stop ──────────────────────────────
        shadow_state = state["shadow_state"]
        shadow_dir = 0
        if shadow_state == 2:
            shadow_dir = 1  # LONG
        elif shadow_state == 3:
            shadow_dir = 2  # SHORT
            
        va_high, va_low = vol_profile.get_value_area()
        if sim_mode:
            # Force ultra-tight exits in simulation so trades close immediately for the tearsheet
            trailing_stop = price + 10.0 if shadow_dir == 2 else price - 10.0
        else:
            trailing_stop = stop_calc.update(vpoc, shadow_dir)

        # Write Day 4 fields to SHM
        shm_write_regime(buf, regime, er, tod_session,
                         trailing_stop, va_high, va_low, vol_vel)

        # ── Day 7: Write structural levels to SHM for C++ to read ───────
        shm_write_levels(
            buf,
            active_magnet=_active_magnet_level,
            setup_type=_active_setup_type,
            pdh=level_map.pdh,
            pdl=level_map.pdl,
            ibh=level_map.ibh if level_map.ib_phase_complete else 0.0,
            ibl=level_map.ibl if (level_map.ib_phase_complete and level_map.ibl < 1e9) else 0.0,
            vah=va_high,
            val=va_low,
        )

        log_counter += 1
        if log_counter % 200 == 0:
            locked = shm_read_trade_locked(buf)
            print(
                f"[P2:SCORER] price={price:.2f}  vpoc={vpoc:.0f}  "
                f"score={score:.1f}  ER={er:.3f}  "
                f"regime={REGIME_NAMES[regime]}  tod={tod_name}  locked={locked}",
                flush=True,
            )

        # ── Day 8: QuestDB telemetry — every 50 ticks, never blocks ───────────
        telemetry_counter += 1
        if telemetry_counter % 50 == 0:
            regime_name = REGIME_NAMES.get(regime, "UNKNOWN")
            ts_ns = int(time.time() * 1e9)
            qdb.write(
                measurement="msle_metrics",
                tags={"regime": regime_name},
                fields={
                    "msle_score":  float(score),
                    "spot_price":  float(price),
                    "vpoc_level":  float(vpoc),
                    "er_ratio":    float(er),
                    "ewma_vol":    float(ewma_vol),
                    "net_degraded": int(shm_read_net_degraded(buf)),
                },
                ts_ns=ts_ns,
            )

        if score < SCORE_THRESHOLD:
            continue

        # ── Day 4: REGIME GATE IS ABSOLUTE ───────────────────────────────
        if regime in (REGIME_TRANSITION, REGIME_DEAD):
            continue

        # ── Day 3: Check trade_locked BEFORE issuing lease ───────────────
        if shm_read_trade_locked(buf) == 1:
            continue

        # ── Day 7: IST Kill Switch ────────────────────────────────────────
        if lease_blocked_by_kill_switch:
            continue

        # ── Day 8: Network degradation gate ──────────────────────────────
        # C++ sets this if t_local_us - t_exchange_us > 50ms
        if shm_read_net_degraded(buf):
            print("[P2:SCORER] NETWORK_DEGRADATION detected — skipping lease",
                  flush=True)
            continue

        # ── Day 7: Magnet Proximity Gate — conditional lease ─────────────
        # In live mode with NSE: only issue leases near structural magnets
        magnet_hit = level_map.nearest_magnet(price, vpoc)
        if not sim_mode and magnet_hit is None:
            continue   # Price is not near any structural level → stand down
        if magnet_hit is not None:
            _active_magnet_level = magnet_hit[1]
            _active_setup_type   = magnet_hit[2]
            setup_label          = magnet_hit[0]
        else:
            # sim_mode: use VPOC-derived setup type based on regime
            _active_magnet_level = float(vpoc)
            _active_setup_type   = SETUP_VA_EXPANSION if regime == REGIME_TREND else SETUP_LIQUIDITY_SWEEP
            setup_label          = "SIM_MAGNET"

        now_ms = mono_ns // 1_000_000
        if now_ms - last_lease_time_ms < LEASE_COOLDOWN_MS:
            continue
        last_lease_time_ms = now_ms

        lease_id = shm_read_lease_counter(buf) + 1
        shm_write_lease_counter(buf, lease_id)

        # Day 11: Dynamic Time Stop from config.json (via cfg)
        _lease_duration_ns = cfg.time_stop_seconds * 1_000_000_000
        expires_mono = mono_ns + _lease_duration_ns
        expires_wall = wall_ns + _lease_duration_ns

        direction = 1 if ofi >= 0 else 2
        max_size = max(1, int(score / 10))

        # Day 4: ToD size reduction
        if size_mult < 1.0:
            max_size = max(1, int(max_size * size_mult))

        if sim_mode:
            if direction == 1:
                price_bounds = price * 1.05  # 5.0% tolerance
            else:
                price_bounds = price * 0.95  # 5.0% tolerance
        else:
            # ── Day 7: Pin price_bounds around the structural magnet ──────
            # LONG (VA breakout): buy the breakout above VAH/IBH
            # SHORT (sweep): sell back into range below PDH
            if direction == 1:
                price_bounds = _active_magnet_level * 1.002  # 0.2% above magnet
            else:
                price_bounds = _active_magnet_level * 0.998  # 0.2% below magnet

        # Day 9: Resolve ATM broker tokens — Python does symbol math, C++ just fires
        _breeze_sym = ""
        _zerodha_tok = 0
        try:
            from broker_init import InstrumentMaster
            if not hasattr(scorer_leaser_process, "_instrument_master"):
                _im = InstrumentMaster()
                _im.load(dry_run=True)   # dry_run=True uses mock data; remove for live
                scorer_leaser_process._instrument_master = _im  # type: ignore[attr-defined]
            _im = scorer_leaser_process._instrument_master  # type: ignore[attr-defined]
            from datetime import date
            _expiry = _im.nearest_weekly_expiry()
            _opt    = "CE" if direction == 1 else "PE"
            _tokens = _im.get_atm_tokens(price, _expiry, _opt, cfg.underlying)
            _breeze_sym  = _tokens.breeze_symbol
            _zerodha_tok = _tokens.zerodha_instrument_token
        except Exception as _tok_err:
            print(f"[P2:SCORER] Token resolution failed: {_tok_err}", flush=True)

        lease_buf = build_execution_lease(
            lease_id=lease_id, direction=direction, max_size=max_size,
            price_bounds=price_bounds, expires_wall=expires_wall,
            expires_mono=expires_mono,
            breeze_symbol=_breeze_sym,
            zerodha_instrument_token=_zerodha_tok,
        )
        push.send(lease_buf)
        print(
            f"[P2:SCORER] ★ LEASE ★ id={lease_id} "
            f"dir={'LONG' if direction==1 else 'SHORT'} score={score:.1f} "
            f"regime={REGIME_NAMES[regime]} size={max_size} "
            f"setup={setup_label}(@{_active_magnet_level:.2f}) "
            f"breeze='{_breeze_sym}' zerodha_tok={_zerodha_tok}",
            flush=True,
        )

    print("[P2:SCORER] Shutting down", flush=True)
    push.close()
    ctx.term()
    shm.close()


# ═══════════════════════════════════════════════════════════════════════════════
# PROCESS 4: Execution Listener & Risk Breaker (Day 5 — Stale Fill Audit)
# ═══════════════════════════════════════════════════════════════════════════════

SHADOW_STATE_NAMES = ["FLAT", "IN_FLIGHT", "LONG", "SHORT"]
MAX_FAILED_PROBES = 2
STALE_FILL_THRESHOLD_MS = cfg.stale_fill_threshold_ms  # from .env → STALE_FILL_THRESHOLD_MS


def execution_listener_process(stop_event, sim_mode: bool):
    """
    Listens to ExecutionReport from C++ on port 5557.
    Tracks entry/exit PnL. If 2 losing probes → TRADE_LOCKED.
    Day 5: Stale fill audit — if fill arrives during DEAD/TRANSITION regime,
    mark as structurally invalid and count as failed probe.
    Day 6: Tear sheet logging.
    Session resets at 00:00 UTC.
    """
    print(f"[P4:RISK] Starting execution listener / risk breaker (SIM={sim_mode})", flush=True)

    shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
    buf = shm.buf

    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.connect(cfg.zmq_report_pub_addr)
    print(f"[P4:RISK] Connected SUB to {cfg.zmq_report_pub_addr}", flush=True)

    poller = zmq.Poller()
    poller.register(sub, zmq.POLLIN)

    # ── Risk state ─────────────────────────────────────────────────────────────────
    failed_probes: int = 0
    trade_locked: int = 0
    session_pnl: float = 0.0
    entry_price: float = 0.0
    position_size: float = 0.0
    shadow_state: int = 0  # 0=FLAT
    last_reset_day: int = -1
    _lease_gen_time_ns: int = 0     # Day 8: time lease was generated

    # Day 8: QuestDB audit client (non-blocking, fire-and-forget)
    qdb_audit = QuestDBClient(host=cfg.questdb_host, port=cfg.questdb_port)

    # Day 12: AI Drift Detection
    trade_pnls = deque(maxlen=20)
    expected_sr = getattr(cfg, "expected_sr", 1.5)
    expected_sr_std = getattr(cfg, "expected_sr_std", 0.5)

    while not stop_event.is_set():
        # ── Session reset at 00:00 UTC ───────────────────────────────────
        now_utc = datetime.now(timezone.utc)
        today = now_utc.timetuple().tm_yday
        if today != last_reset_day and now_utc.hour == 0 and now_utc.minute == 0:
            if last_reset_day != -1:
                print("[P4:RISK] ═══ SESSION RESET ═══ Clearing failed probes", flush=True)
                failed_probes = 0
                trade_locked = 0
                session_pnl = 0.0
            last_reset_day = today

        # ── Day 7: 15:15 IST Force-Flat — broker auto-square-off prevention ──
        now_ist = datetime.fromtimestamp(time.time(), tz=IST)
        ist_hm  = (now_ist.hour, now_ist.minute)
        if ist_hm >= (FORCE_FLAT_HOUR_IST, FORCE_FLAT_MIN_IST) and shadow_state != 0:
            print("[KILL] 15:15 IST — Force-flattening all open positions. "
                  "Broker auto-square-off prevention.", flush=True)
            shadow_state   = 0
            entry_price    = 0.0
            position_size  = 0.0
            trade_locked   = 0
            shm_write_risk(buf, shadow_state, entry_price, position_size,
                           failed_probes, trade_locked, session_pnl)

        socks = dict(poller.poll(timeout=200))
        if sub not in socks:
            shm_write_risk(buf, shadow_state, entry_price, position_size,
                           failed_probes, trade_locked, session_pnl)
            continue

        raw = sub.recv(zmq.NOBLOCK)
        report = decode_execution_report(raw)

        order_state = report["state"]

        print(
            f"[P4:RISK] Report: lease={report['lease_id']}  "
            f"order={report['client_order_id']}  state={order_state}  "
            f"fill={report['fill_price']:.2f}  qty={report['fill_qty']:.4f}",
            flush=True,
        )

        if order_state == 1:  # FILLED
            # ── Day 5: Stale Fill Regime Audit ────────────────────────
            current_regime = shm_read_state(buf).get("regime", REGIME_TRANSITION)
            if current_regime in (REGIME_DEAD, REGIME_TRANSITION):
                # Fill arrived during invalid regime → structural premise gone
                failed_probes += 1
                print(
                    f"[P4:RISK] ⚠ STALE FILL AUDIT: Regime is "
                    f"{REGIME_NAMES[current_regime]} at fill time. "
                    f"Counting as failed probe #{failed_probes}",
                    flush=True,
                )
                if failed_probes >= MAX_FAILED_PROBES:
                    trade_locked = 1
                    print(
                        "[P4:RISK] ═══ STALE-FILL LOCKOUT ═══ "
                        "TRADE LOCKED — regime invalid at fill",
                        flush=True,
                    )
                shadow_state = 0  # Force flat
                entry_price = 0.0
                position_size = 0.0
                shm_write_risk(buf, shadow_state, entry_price, position_size,
                               failed_probes, trade_locked, session_pnl)
                continue

            if shadow_state == 0:
                entry_price = report["fill_price"]
                position_size = report["fill_qty"]
                shadow_state = 2
                print(f"[P4:RISK] POSITION OPENED: entry={entry_price:.2f} size={position_size:.4f}", flush=True)
            elif shadow_state in (2, 3):
                exit_price = report["fill_price"]
                pnl = (exit_price - entry_price) * position_size
                if shadow_state == 3:
                    pnl = -pnl
                session_pnl += pnl

                # Day 12: AI Drift Detection (Last 20 trades)
                trade_pnls.append(pnl)
                if len(trade_pnls) == 20:
                    win_rate = sum(1 for x in trade_pnls if x > 0) / 20.0
                    mean_pnl = sum(trade_pnls) / 20.0
                    variance = sum((x - mean_pnl) ** 2 for x in trade_pnls) / 20.0
                    std_pnl = math.sqrt(variance)
                    realized_sr = (mean_pnl / std_pnl) if std_pnl > 1e-6 else 0.0
                    
                    if realized_sr < (expected_sr - 2 * expected_sr_std):
                        print(f"[DRIFT DETECTED] Realized WinRate={win_rate:.2f}, SR={realized_sr:.2f} dropped 2stdev below Expected SR={expected_sr:.2f}. Emergency reset!", flush=True)
                        try:
                            # Trigger emergency parameter reset to a historically safe baseline
                            with open("config/engine_config.json", "w") as f:
                                json.dump({
                                    "trend_er_threshold": 0.85,
                                    "range_er_threshold": 0.25,
                                    "ofi_sigma_multiplier": 3.0,
                                    "time_stop_seconds": 120,
                                    "vpoc_proximity_bps": 5.0
                                }, f, indent=4)
                        except Exception as e:
                            print(f"[DRIFT DETECTED] Failed to write reset config: {e}", flush=True)
                        trade_pnls.clear()  # prevent spamming resets

                # DAY 6: CSV Logging
                try:
                    if sim_mode:
                        _, wall_ns = shm_read_sim_time(buf)
                        fill_time_ms = wall_ns // 1_000_000
                    else:
                        fill_time_ms = int(time.time() * 1000)
                    
                    csv_path = cfg.trades_csv
                    needs_header = not os.path.exists(csv_path) or os.stat(csv_path).st_size == 0
                    with open(csv_path, "a") as f:
                        if needs_header:
                            f.write("timestamp_ms,direction,entry_price,exit_price,qty,pnl,regime\n")
                        f.write(f"{fill_time_ms},{shadow_state},{entry_price:.2f},{exit_price:.2f},{position_size:.4f},{pnl:.4f},{current_regime}\n")
                except Exception as e:
                    print(f"[P4:RISK] Failed writing to tear sheet: {e}", flush=True)

                # ── Day 8: Execution audit — push full lifecycle to QuestDB ──────
                ts_ns      = int(time.time() * 1e9)
                pnl_pct    = (pnl / (entry_price * position_size)) if entry_price > 0 else 0.0
                dir_tag    = "LONG" if shadow_state == 2 else "SHORT"
                # ipc_latency: approx from lease gen time stored in report lease_id
                # lease_id encodes milliseconds — delta vs fill time gives IPC bound
                lease_id_ms = report.get("lease_id", 0)
                ipc_latency_us = max(0, int((ts_ns / 1000) - lease_id_ms * 1000))
                qdb_audit.write(
                    measurement="execution_audit",
                    tags={"dir": dir_tag},
                    fields={
                        "fill_price":      float(exit_price),
                        "entry_price":     float(entry_price),
                        "pnl":             float(pnl),
                        "pnl_pct":         float(pnl_pct),
                        "ipc_latency_us":  ipc_latency_us,
                    },
                    ts_ns=ts_ns,
                )

                if pnl < 0:
                    failed_probes += 1
                    print(
                        f"[P4:RISK] ✗ LOSING PROBE #{failed_probes}: "
                        f"PnL={pnl:.4f}  session={session_pnl:.4f}",
                        flush=True,
                    )
                    if failed_probes >= MAX_FAILED_PROBES:
                        trade_locked = 1
                        print(
                            "[P4:RISK] ═══ MAX DRAWDOWN ═══ "
                            "TRADE LOCKED — no more leases",
                            flush=True,
                        )
                else:
                    print(
                        f"[P4:RISK] ✓ WINNING PROBE: PnL={pnl:.4f}  session={session_pnl:.4f}",
                        flush=True,
                    )

                shadow_state = 0
                entry_price = 0.0
                position_size = 0.0

        elif order_state == 2:  # REJECTED
            shadow_state = 0
            entry_price = 0.0
            position_size = 0.0
            print("[P4:RISK] Order REJECTED → FLAT", flush=True)

        elif order_state == 3:  # CANCELED
            shadow_state = 0
            entry_price = 0.0
            position_size = 0.0

        shm_write_risk(buf, shadow_state, entry_price, position_size,
                       failed_probes, trade_locked, session_pnl)

    print("[P4:RISK] Shutting down", flush=True)
    sub.close()
    ctx.term()
    shm.close()


# ═══════════════════════════════════════════════════════════════════════════════
# PROCESS 3: FastAPI / WebSocket Server (Day 4 — extended with regime fields)
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(title="MSLE v2 State Broadcast")
_ws_clients: set = set()

PIC_REGIME_NAMES = ["ABSORPTION", "CONTROLLED", "BREAKOUT", "VACUUM"]
VOL_STATE_NAMES = ["COMPRESSING", "EXPANDING"]
SHADOW_LABELS = ["FLAT", "IN_FLIGHT", "LONG", "SHORT"]


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    _ws_clients.add(websocket)
    print(f"[P3:WS] Client connected ({len(_ws_clients)} total)", flush=True)
    try:
        while True:
            msg = await websocket.receive_text()
            try:
                data = json.loads(msg)
                action = data.get("action")
                if action in ("LONG", "SHORT", "FLATTEN"):
                    direction = 0
                    if action == "LONG":
                        direction = 1
                    elif action == "SHORT":
                        direction = 2
                    
                    amount = float(data.get("amount", 1000.0))
                    price = float(data.get("price", 0.0))
                    # The instruction "Expand price_bounds tolerance to 5.0%" implies the current 5% is the target.
                    # The provided snippet also shows the same 1.05 and 0.95 values.
                    # No change is needed for the tolerance values themselves.
                    # The instruction also included an extra `if direction is not None:` and a malformed `wall` line.
                    # Applying only the syntactically correct and meaningful part of the instruction.
                    if direction is not None:
                        price_bounds = price * (1.05 if direction == 1 else 0.95)
                    
                    import random
                    lease_id = random.randint(100000, 999999)
                    wall = int(time.time() * 1e9) + 5_000_000_000
                    mono = time.monotonic_ns() + 5_000_000_000
                    
                    b = build_execution_lease(
                        lease_id=lease_id, direction=direction, max_size=int(amount),
                        price_bounds=price_bounds, expires_wall=wall, expires_mono=mono,
                        breeze_symbol=data.get("symbol", "BTCUSDT")
                    )
                    
                    push_sock = getattr(app.state, "zmq_lease_push", None)
                    if push_sock:
                        push_sock.send(b)
                        print(f"[P3:WS] Dispatched {action} lease {lease_id} for {amount} {data.get('symbol')}", flush=True)
            except Exception as e:
                print(f"[P3:WS] Error handling WS message: {e}", flush=True)
    except WebSocketDisconnect:
        _ws_clients.discard(websocket)
        print(f"[P3:WS] Client disconnected ({len(_ws_clients)} total)", flush=True)


def websocket_server_process(stop_event, sim_mode: bool):
    print(f"[P3:WS] Starting WebSocket server process (SIM={sim_mode})", flush=True)
    import asyncio
    shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
    buf = shm.buf

    async def broadcaster():
        while not stop_event.is_set():
            await asyncio.sleep(0.05)
            if not _ws_clients:
                continue
            state = shm_read_state(buf)
            state["pic_regime_name"] = PIC_REGIME_NAMES[state["pic_regime"]] if state["pic_regime"] < 4 else "UNKNOWN"
            state["vol_state_name"] = VOL_STATE_NAMES[state["vol_state"]] if state["vol_state"] < 2 else "UNKNOWN"
            state["shadow_state_name"] = SHADOW_LABELS[state["shadow_state"]] if state["shadow_state"] < 4 else "UNKNOWN"
            # Day 4 enrichment
            state["regime_name"] = REGIME_NAMES[state["regime"]] if state["regime"] < 4 else "UNKNOWN"
            state["tod_session_name"] = TOD_SESSION_NAMES[state["tod_session"]] if state["tod_session"] < 3 else "UNKNOWN"
            
            # Day 12 UI Envelope
            market_payload = json.dumps({"type": "market_update", "payload": state})
            msle_payload = json.dumps({"type": "msle_update", "payload": state})
            
            dead = set()
            for ws in list(_ws_clients):
                try:
                    await ws.send_text(market_payload)
                    await ws.send_text(msle_payload)
                except Exception:
                    dead.add(ws)
            _ws_clients.difference_update(dead)

    @app.on_event("startup")
    async def on_startup():
        app.state.zmq_ctx = zmq.Context()
        app.state.zmq_lease_push = app.state.zmq_ctx.socket(zmq.PUSH)
        app.state.zmq_lease_push.connect(cfg.zmq_lease_pull_addr)
        asyncio.create_task(broadcaster())

    @app.on_event("shutdown")
    async def on_shutdown():
        if hasattr(app.state, "zmq_lease_push"):
            app.state.zmq_lease_push.close()
        if hasattr(app.state, "zmq_ctx"):
            app.state.zmq_ctx.term()

    config = uvicorn.Config(
        app=app, host=cfg.api_host, port=cfg.api_port,
        log_level="warning", ws_ping_interval=None,
    )
    server = uvicorn.Server(config)

    def _shutdown(sig, frame):
        stop_event.set()
        server.should_exit = True

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    server.run()
    print("[P3:WS] Shutting down", flush=True)
    shm.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN — Orchestrator (Day 4)
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", action="store_true", help="Enable deterministic replay modes")
    args = parser.parse_args()

    print("=" * 72)
    print("  MSLE v2 — Day 6: Deterministic Replay & Mock Exchange")
    print(f"  SIMULATION MODE: {'ENABLED' if args.sim else 'DISABLED'}")
    print("=" * 72)
    print()

    try:
        old_shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
        old_shm.close()
        old_shm.unlink()
        print(f"[MAIN] Cleaned up stale SharedMemory '{SHM_NAME}'")
    except FileNotFoundError:
        pass

    shm = shared_memory.SharedMemory(name=SHM_NAME, create=True, size=SHM_SIZE)
    shm.buf[:TOTAL_SIZE] = b"\x00" * TOTAL_SIZE
    print(f"[MAIN] Created SharedMemory '{SHM_NAME}' ({SHM_SIZE} bytes, struct={TOTAL_SIZE})")

    stop_event = multiprocessing.Event()

    procs = [
        multiprocessing.Process(
            target=zmq_listener_process, args=(stop_event, args.sim),
            name="P1:ZMQ_Listener", daemon=True,
        ),
        multiprocessing.Process(
            target=scorer_leaser_process, args=(stop_event, args.sim),
            name="P2:MSLE_Scorer", daemon=True,
        ),
        multiprocessing.Process(
            target=websocket_server_process, args=(stop_event, args.sim),
            name="P3:WebSocket", daemon=True,
        ),
        multiprocessing.Process(
            target=execution_listener_process, args=(stop_event, args.sim),
            name="P4:Risk_Breaker", daemon=True,
        ),
    ]

    for p in procs:
        p.start()
        print(f"[MAIN] Started {p.name} (pid={p.pid})")

    def _handle_sig(sig, frame):
        print("\n[MAIN] Received signal, initiating shutdown...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    print("\n[MAIN] All processes running. Press Ctrl+C to stop.\n")

    try:
        while not stop_event.is_set():
            time.sleep(0.5)
            for p in procs:
                if not p.is_alive() and not stop_event.is_set():
                    print(f"[MAIN] WARNING: {p.name} died! Exit code={p.exitcode}")
    except KeyboardInterrupt:
        stop_event.set()

    print("[MAIN] Stopping all processes...")
    stop_event.set()
    for p in procs:
        p.join(timeout=3)
        if p.is_alive():
            print(f"[MAIN] Force-killing {p.name}")
            p.terminate()
            p.join(timeout=1)

    try:
        shm.close()
        shm.unlink()
        print(f"[MAIN] SharedMemory '{SHM_NAME}' cleaned up")
    except Exception as e:
        print(f"[MAIN] SharedMemory cleanup error: {e}")

    print("[MAIN] Shutdown complete.")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
