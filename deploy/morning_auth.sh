#!/usr/bin/env bash
# Crontab: 30 08 * * 1-5 /opt/msle/deploy/morning_auth.sh

echo "[$(date)] Running Morning Broker Authentication..."
cd /opt/msle
python3 python/broker_init.py

echo "[$(date)] Assuming auth succeeded. ZMQ AuthPayload pushed."
