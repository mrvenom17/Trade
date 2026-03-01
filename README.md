# MSLE v2 — Unified Market State & Liquidity Engine

**Day 1: The Plumbing & Chaos Test**

IPC layer, state management, and failure detection. Zero trading logic. Zero live data.

---

## Architecture

```
┌────────────────────┐     ZMQ PUB (5555)    ┌────────────────────────────┐
│  C++ Chaos Engine  │ ───────────────────▶   │   Python Brain             │
│  (1kHz Publisher)  │                        │   P1: ZMQ Listener         │
│                    │     ZMQ PUSH (5556)    │   P2: Scorer/Leaser Stub   │
│  Lease Validator   │ ◀───────────────────   │   P3: FastAPI WebSocket    │
│  Chaos Injector    │                        │                            │
└────────────────────┘                        └──────────┬─────────────────┘
                                                         │ WebSocket (8000)
                                                         ▼
                                              ┌────────────────────────────┐
                                              │  React Cockpit (Vite)      │
                                              │  Zustand + Staleness Check │
                                              │  100ms → STALE overlay     │
                                              └────────────────────────────┘
```

## Prerequisites

| Tool | Version | Install (macOS) |
|------|---------|-----------------|
| FlatBuffers | ≥ 23.5 | `brew install flatbuffers` |
| ZeroMQ | ≥ 4.3 | `brew install zeromq cppzmq` |
| CMake | ≥ 3.16 | `brew install cmake pkg-config` |
| Python | ≥ 3.11 | `brew install python@3.11` |
| Node.js | ≥ 18 | `brew install node` |

---

## Build & Run

### 1. Compile FlatBuffers Schema

```bash
# From project root
flatc --cpp --python -o generated/ schema.fbs
```

This generates:
- `generated/schema_generated.h` (used by C++)
- `generated/MSLE/` Python modules (informational — engine.py decodes inline)

### 2. Build C++ Chaos Engine

```bash
cd cpp
mkdir -p build && cd build
cmake ..
make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
```

### 3. Install Python Dependencies

```bash
cd python
pip install -r requirements.txt
```

### 4. Install React UI Dependencies

```bash
cd ui
npm install
```

### 5. Run the Full Stack

Open **three terminal windows**:

**Terminal 1 — C++ Engine:**
```bash
cd cpp/build
./chaos_engine
```

**Terminal 2 — Python Brain:**
```bash
cd python
python engine.py
```

**Terminal 3 — React UI:**
```bash
cd ui
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Chaos Injection Flags

Run the C++ engine with any combination:

```bash
# Inject sequence gaps (Python detects → SEQ_GAP → UI turns gray)
./chaos_engine --drop-seq

# Inject 200ms delay (React detects > 100ms → STALE overlay)
./chaos_engine --delay-ms=200

# Corrupt OFI with NaN (UI shows "NaN" in red)
./chaos_engine --corrupt-ofi

# Internally replay a stale lease (tests rejection logic)
./chaos_engine --replay-lease

# All chaos at once
./chaos_engine --drop-seq --delay-ms=150 --corrupt-ofi --replay-lease
```

---

## Kill Test — The Critical Proof

This proves the C++ engine safely locks when Python dies mid-lease.

### Steps:

1. **Start C++ engine** (Terminal 1): `cd cpp/build && ./chaos_engine`
2. **Start Python brain** (Terminal 2): `cd python && python engine.py`
3. **Start React UI** (Terminal 3): `cd ui && npm run dev`
4. **Observe** the React UI at `localhost:5173` — numbers updating, no gray overlay.
5. **Kill Python** in Terminal 2: `Ctrl+C` or `kill -9 $(pgrep -f engine.py)`

### Expected Result:

| Component | Behavior |
|-----------|----------|
| **C++ Engine** | Prints `LEASE EXPIRED` within 500ms (monotonic clock expires the last lease). Continues running but accepts no new leases. |
| **React UI** | Snaps to gray overlay within 100ms. Shows **"DATA STALE / TRADING LOCKED"**. All numbers freeze at last known values. |
| **Python** | Dead. SharedMemory may linger — next `engine.py` launch auto-cleans it. |

### Why This Works:

- Lease expiry is **monotonic-only** (`std::chrono::steady_clock`), not wall-clock.
- Python death means no new leases arrive → C++ just expires the last one.
- React's 50ms staleness check detects the data gap independently.
- No component trusts another — each has its own failure detection.

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **ZMQ_CONFLATE on SUB** | Drop backlogs. We always want the latest tick, never a stale queue. |
| **SharedMemory (not pipes/queues)** | Zero-copy IPC between Python processes. Fixed struct layout. |
| **Monotonic lease expiry** | Wall clocks can be adjusted (NTP, manual). `steady_clock` cannot. |
| **No asyncio for ingestion** | `multiprocessing` gives true process isolation. ZMQ handles the event loop. |
| **No UI animations** | Safety UI must snap instantly. Animations hide state transition latency. |
| **50ms staleness check** | 100ms threshold needs at least 2x sampling rate to avoid aliasing. |

---

## File Structure

```
Trade/
├── schema.fbs                 # FlatBuffers IDL
├── README.md                  # This file
├── cpp/
│   ├── CMakeLists.txt         # CMake build
│   └── main.cpp               # Chaos engine
├── python/
│   ├── engine.py              # Multiprocessing brain
│   └── requirements.txt       # Python deps
└── ui/
    ├── package.json           # Vite + React + Zustand
    ├── vite.config.js
    ├── index.html
    └── src/
        ├── main.jsx
        ├── App.jsx
        ├── index.css
        ├── Terminal.jsx       # Cockpit component
        └── Terminal.css       # Terminal styles
```
