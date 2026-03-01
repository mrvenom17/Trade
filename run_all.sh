#!/usr/bin/env bash
set -e

# Base directory
DIR="/Users/alaysharma/VS_Code/Trade"
cd "$DIR"

echo "=========================================================="
echo " 1. STARTING API INGESTION & TESTING BROKER CONNECTIONS   "
echo "=========================================================="
# Run the morning ritual. Remove --dry-run if you want real live connections.
# This script authenticates with Kite/Breeze, loads the instrument master,
# and pushes the AuthPayload ZMQ packet to port 5558.
python3 python/broker_init.py

echo ""
echo "=========================================================="
echo " BROKER INIT SUCCESSFUL! LAUNCHING SUBSYSTEM TERMINALS... "
echo "=========================================================="

# Terminal 1: Cloud Watchdog (Dead Man's Switch)
osascript -e "tell app \"Terminal\" to do script \"cd $DIR && echo '>>> CLOUD WATCHDOG <<<' && python3 python/watchdog.py\""

sleep 1

# Terminal 2: C++ Chaos Engine
# Let the Watchdog spin up first, then start the C++ binary which pulses heartbeats
osascript -e "tell app \"Terminal\" to do script \"cd $DIR && echo '>>> C++ CHAOS ENGINE <<<' && ./cpp/build/chaos_engine\""

sleep 2

# Terminal 3: Python Trading Engine
# Wait for C++ Engine to bind all its ZMQ sockets (PUB/PULL), then connect the Python engine
osascript -e "tell app \"Terminal\" to do script \"cd $DIR && echo '>>> PYTHON EXECUTION ENGINE <<<' && python3 python/engine.py\""

echo "All components spawned in separate Terminal windows. Check the newly opened windows."
