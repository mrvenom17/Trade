#!/usr/bin/env bash
set -e
source .env

echo "=========================================================="
echo " Starting MSLE v2 Live Engine (Binance Crypto-Only) "
echo "=========================================================="

# 1. Run Python morning authentication (ignoring Indian broker failure)
python3 python/broker_init.py

# 2. Start C++ Chaos Engine
echo "Starting C++ Native Engine (chaos_engine)..."
./cpp/build/chaos_engine > eng_live.log 2>&1 &
CPP_PID=$!

# 3. Start Python Engine (API + WebSocket + Analytics)
echo "Starting Python Scorer/Risk/API (engine.py)..."
python3 python/engine.py > py_live.log 2>&1 &
PY_PID=$!

echo "Systems active!"
echo "C++ PID: $CPP_PID  |  Python PID: $PY_PID"
echo "API Websocket running on ws://localhost:8000/ws"
echo "React UI running on http://localhost:5173"
echo "Tail eng_live.log and py_live.log for output."
echo "Press Ctrl+C to terminate both engines."

cleanup() {
    echo -e "\nCaught termination signal. Bringing down engines..."
    kill $CPP_PID $PY_PID 2>/dev/null
    wait $CPP_PID $PY_PID 2>/dev/null
    echo "Graceful shutdown complete."
    exit 0
}

trap cleanup SIGINT SIGTERM

wait
