#!/usr/bin/env bash
# run_optimizer.sh
# Crontab runner to be executed nightly at 00:30 IST

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$DIR")"

cd "$PROJECT_ROOT"

# Ensure the environment variables exist
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

echo "========================================================="
echo " NIGHTLY AI GOVERNOR WFO"
echo " Date: $(date)"
echo "========================================================="

# The Optuna script runs the engine 100 times over the last 14 days of vault ticks
python3 optimizer.py

echo "[WFO] Optimization schedule complete. New thresholds injected to config.json."
