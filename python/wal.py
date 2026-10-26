"""
DuckDB write-ahead log: parent orders, child orders, fills, kill-switch state.

Every write goes through asyncio.to_thread behind one asyncio.Lock, so the
event loop never blocks on disk and the (non-thread-safe) connection is only
ever touched by one worker at a time.
"""
import asyncio
import time

import duckdb

_SCHEMA = """
CREATE TABLE IF NOT EXISTS parent_orders (
    parent_id VARCHAR PRIMARY KEY, ts DOUBLE, symbol VARCHAR, side VARCHAR,
    qty INTEGER, mode VARCHAR, alpha DOUBLE, status VARCHAR);
CREATE TABLE IF NOT EXISTS child_orders (
    order_id VARCHAR PRIMARY KEY, parent_id VARCHAR, ts DOUBLE, qty INTEGER,
    price DOUBLE, mod_count INTEGER, status VARCHAR);
CREATE TABLE IF NOT EXISTS fills (
    ts DOUBLE, order_id VARCHAR, symbol VARCHAR, side VARCHAR, qty INTEGER, price DOUBLE);
CREATE TABLE IF NOT EXISTS kill_state (
    key VARCHAR PRIMARY KEY, active BOOLEAN, ts DOUBLE, reason VARCHAR);
CREATE TABLE IF NOT EXISTS session (
    day INTEGER PRIMARY KEY, hwm DOUBLE);
"""


class WAL:
    def __init__(self, path: str):
        self.con = duckdb.connect(path)
        self.con.execute(_SCHEMA)
        self._lock = asyncio.Lock()

    async def _x(self, sql: str, params=()):
        async with self._lock:
            return await asyncio.to_thread(lambda: self.con.execute(sql, params).fetchall())

    # ── writes ──────────────────────────────────────────────────────────────
    async def parent(self, pid, symbol, side, qty, mode, alpha, status="OPEN"):
        await self._x("INSERT OR REPLACE INTO parent_orders VALUES (?,?,?,?,?,?,?,?)",
                      (pid, time.time(), symbol, side, qty, mode, alpha, status))

    async def parent_status(self, pid, status):
        await self._x("UPDATE parent_orders SET status=? WHERE parent_id=?", (status, pid))

    async def child(self, oid, pid, qty, price, mod_count, status):
        await self._x("INSERT OR REPLACE INTO child_orders VALUES (?,?,?,?,?,?,?)",
                      (oid, pid, time.time(), qty, price, mod_count, status))

    async def fill(self, oid, symbol, side, qty, price):
        await self._x("INSERT INTO fills VALUES (?,?,?,?,?,?)",
                      (time.time(), oid, symbol, side, qty, price))

    async def set_kill(self, key, reason):
        await self._x("INSERT OR REPLACE INTO kill_state VALUES (?,?,?,?)",
                      (key, True, time.time(), reason))
        await self._x("CHECKPOINT")  # flush to the main DB file, not just duckdb's WAL

    async def clear_kill(self, key):
        await self._x("UPDATE kill_state SET active=false, ts=? WHERE key=?", (time.time(), key))

    async def set_hwm(self, day, hwm):
        await self._x("INSERT OR REPLACE INTO session VALUES (?,?)", (day, hwm))

    # ── reads (startup / reconciliation) ────────────────────────────────────
    async def active_kills(self) -> dict:
        return {k: r for k, r in await self._x(
            "SELECT key, reason FROM kill_state WHERE active")}

    async def hwm(self, day):
        rows = await self._x("SELECT hwm FROM session WHERE day=?", (day,))
        return rows[0][0] if rows else None

    async def fills_since(self, symbol, ts):
        return await self._x(
            "SELECT side, qty, price FROM fills WHERE symbol=? AND ts>=? ORDER BY ts", (symbol, ts))

    async def filled_qty(self, order_id) -> int:
        rows = await self._x("SELECT COALESCE(SUM(qty),0) FROM fills WHERE order_id=?", (order_id,))
        return int(rows[0][0])

    async def net_qty(self, symbol) -> int:
        rows = await self._x(
            "SELECT COALESCE(SUM(CASE WHEN side='BUY' THEN qty ELSE -qty END),0) "
            "FROM fills WHERE symbol=?", (symbol,))
        return int(rows[0][0])
