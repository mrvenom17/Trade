#!/usr/bin/env bash
# Crontab: 15 15 * * 1-5 /opt/msle/deploy/eod_flatten.sh

echo "[$(date)] End of Day Flatten initiated..."
cd /opt/msle

# 1. Fire FLATTEN_BOOK payload (direction=99) into ZMQ push pipe
python3 -c "
import zmq, struct
ctx = zmq.Context()
push = ctx.socket(zmq.PUSH)
push.connect('tcp://127.0.0.1:5556') # Default LEASE_PULL

# Payload matches FlatBuffers ExecutionLease schema structure.
# For simplicity in this bash script context, we assume the Python
# engine has an eod_flatten function we can call, or we just rely
# on structural exit router dumping positions if we kill the score.
#
# But for exact implementation based on Day 10 spec (direction=99):
import sys; sys.path.insert(0,'python'); from engine import build_execution_lease
print('Sending FLATTEN_BOOK direction=99...')
buf = build_execution_lease(expire_in_ns=1000000000, 
                            direction=99,
                            price_bounds=0.0,
                            breeze_sym='FLAT',
                            zerodha_token=0)
push.send(buf)
"

echo "FLATTEN_BOOK sent. Waiting 5 seconds before stopping engine..."
sleep 5
sudo systemctl stop chaos_engine

echo "[$(date)] Archiving tick vault..."
TODAY=$(date +"%Y%m%d")
zip -9 -j tick_vault_${TODAY}.zip tick_vault_${TODAY}.bin
echo "Moving to S3..."
# aws s3 cp tick_vault_${TODAY}.zip s3://msle-tick-data/day10/
echo "Done."
