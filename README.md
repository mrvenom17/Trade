# MSLE v2 — Unified Market State & Liquidity Engine

## Executive Summary

MSLE v2 is an institutional-grade, zero-allocation pipeline meant for high-frequency liquidity sensing, state propagation, and dynamic option execution. The platform tackles structural alpha generation without compromising on safety, using hard-time boundaries and independent failover mechanics for trading on Indian markets (ICICI Breeze & Zerodha Kite) and Crypto integrations.

It enforces a multiprocess constraint architecture where memory leaks, IO-lag, and UI hangs are fundamentally separated by design, avoiding systemic failures in critical live money situations.

For a deeper dive into the system infrastructure, review [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Tech Stack & Dependencies

*   **Low-Level Ticker/Exec (C++)**: `cppzmq`, `flatbuffers`, `boost` (Beast/WS), `rapidjson`/`simdjson`, `openssl`, `libcurl`
*   **Analytical Brain (Python)**: `pyzmq`, `flatbuffers`, `fastapi`, `uvicorn`, `websockets`, `numpy`, `numba`, `pandas`, `python-dotenv` 
*   **Cockpit Visualization (Node/React)**: `react`, `vite`, `zustand`, `lightweight-charts`
*   **Observability / Persist**: `QuestDB` (UDP over Influx Line Protocol)

---

## Directory Structure

```text
Trade/
├── ARCHITECTURE.md          # Detailed engineering documentation
├── pyproject.toml           # Python testing and build definitions
├── config/                  # Fallback runtime JSON configurations 
├── cpp/                     # High-performance C++ chaos/ingest engine
├── data/                    # Local cache directory for CSV replays
├── deploy/                  # Linux systemd shell scripts / runners
├── python/                  # Python multi-process brain (Analytics, API, SHM)
│   ├── engine.py            # Primary process entry point
│   ├── msle_config.py       # Centralized config unifier (.env + json)
│   └── broker_init.py       # Auth ritual handling script
├── schema/                  # FlatBuffers definitions (msle.fbs)
├── scripts/                 # Simulation components & Mock Data generator
├── tests/                   # Pytest suite categorised by development iteration (Day 1..9)
└── ui/                      # React-based real-time trading Cockpit 
```

---

## Setup & Installation

### 1. Prerequisites 
- Recommend **Linux** for kernel tuning (macOS supported natively for dev)
- `>= Python 3.11`, `>= CMake 3.16`, `>= Node.js 18`
- `flatc` (FlatBuffers Compiler v23.5+)

### 2. Environment Configuration
Create a `.env` in the root folder bridging local ports and credentials:

```bash
# Example .env Layout
BREEZE_API_KEY="your_breeze_key"
BREEZE_SESSION_TOKEN="daily_breeze_session"

KITE_API_KEY="your_kite_key"
KITE_ACCESS_TOKEN="daily_kite_access"

# Port Routing
ZMQ_PORT_MARKET_PUB=5555
ZMQ_PORT_LEASE_PULL=5556
ZMQ_PORT_REPORT_PUB=5557
ZMQ_PORT_AUTH_PULL=5558

# Strategy Tuning
SHM_NAME="msle_v2_state"
MSLE_SCORE_THRESHOLD=75.0

# Optional Infrastructure 
QUESTDB_HOST="127.0.0.1"
QUESTDB_PORT=9009
```

### 3. Build Subsystems

**Compile Global Object Schemas (FlatBuffers)**:
```bash
flatc --cpp --python -o cpp/generated/ schema/msle.fbs
# Also generate the python imports:
flatc --python -o python/ schema/msle.fbs
```

**Build C++ HFT Component**:
```bash
cd cpp && mkdir -p build && cd build
cmake ..
make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
```

**Install Python Dependencies**:
```bash
cd python
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Install React Dashboard**:
```bash
cd ui && npm install
# Run dashboard component locally
npm run dev
```

---

## Core Operational Flow

1. **Morning Ritual** (`08:30 IST`): Run `cd python && python broker_init.py` to negotiate OAuth handshakes with both brokers, compile an instrument master payload and dispatch the credentials via ZMQ to C++.
2. **Cold Start**: Run `cpp/build/chaos_engine`. The process validates memory locking attributes, pre-allocates SPSC bounds, binds to internal queues and begins tracking the global state, publishing flatbuffers to `ZMQ 5555`. 
3. **Analytics Spinup**: Run `cd python && python engine.py`. Launches 5 explicit Sub-Processes bridging python calculation over NumPy loops, directly exposing POSIX mapped arrays for the Vite dashboard. React polling handles UI rendering completely separated from trading bottlenecks.

---

## Testing & Continuous Integration

*   **Unit & Inter-Process Assertions**: Written entirely in Pytest within `tests/`. Designed to emulate chaos conditions (e.g., dropping sequence IDs, forcing negative SHM reads). Run validation via:
```bash
pytest -q tests/
```
*   **Virtual Clocks & Deterministic Checks**: You can launch the system using `--sim` flags to avoid network IO. Accompanied by the `scripts/generate_mock_data.py` routine, the simulation feeder pushes consistent replay ticks across dummy time-bands, guaranteeing alpha metrics match deterministic test runs accurately spanning versions.
