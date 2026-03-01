#!/usr/bin/env bash
# MSLE v2 — Day 10: Bare-Metal Deployment Script
# ═════════════════════════════════════════════════════════════

set -euo pipefail

echo "====================================================="
echo " Deploying MSLE v2 HFT Engine to /opt/msle"
echo "====================================================="

# 1. Build C++ Engine
echo "[1/4] Building C++ engine..."
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 2. Copy binary to standard location (assuming we are running from /opt/msle)
# In reality you'd copy to /usr/local/bin or similar, but we keep it contained.
echo "[2/4] Build complete. Binary at ./build/chaos_engine"

# 3. Install systemd service
if [ -d "/etc/systemd/system" ]; then
    echo "[3/4] Installing systemd service..."
    sudo cp deploy/chaos_engine.service /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable chaos_engine.service
    echo "Service enabled. Start with: sudo systemctl start chaos_engine"
else
    echo "[3/4] /etc/systemd/system not found (not Ubuntu?). Skipping systemd."
fi

# 4. Kernel Tuning Check
echo "[4/4] Checking GRUB for CPU pinning (isolcpus)..."
if grep -q "isolcpus" /etc/default/grub 2>/dev/null; then
    echo "  -> isolcpus is configured. Good."
else
    echo "  -> WARNING: 'isolcpus' not found in /etc/default/grub"
    echo "     Consider adding GRUB_CMDLINE_LINUX_DEFAULT=\"isolcpus=2\""
    echo "     and running sudo update-grub for perfect thread isolation."
fi

echo "====================================================="
echo " DEPLOYMENT COMPLETE"
echo "====================================================="
