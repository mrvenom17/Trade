#!/bin/bash
# MSLE Command Center on macOS: keeps the dashboard running and the Mac awake (caffeinate), so the Sunday
# 06:00 UTC (11:30 IST) ForexFactory sync and the Tuesday 06:25 IST Gotobi ticket are never missed.
#
#   scripts/run_mac_dashboard.sh            run in this terminal (Ctrl-C stops it)
#   scripts/run_mac_dashboard.sh install    install as a login LaunchAgent (auto-start, restarted if it dies)
#   scripts/run_mac_dashboard.sh uninstall  remove the LaunchAgent
#   scripts/run_mac_dashboard.sh mql5       copy mql5/MSLE_Export.mq5 into MT5's MQL5/Indicators (then compile it)
#
# caffeinate -i -s blocks idle sleep (and system sleep on mains power). Closing the lid still sleeps a MacBook
# unless it runs clamshell with an external display: leave the lid open on trading nights.
# Port: $MSLE_PORT (default 8000). Logs: data/dashboard.log
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${MSLE_PORT:-8000}"
LABEL="com.msle.dashboard"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
MT5="$HOME/Library/Application Support/net.metaquotes.wine.metatrader5/drive_c/Program Files/MetaTrader 5/MQL5"

case "${1:-run}" in
  run)
    cd "$REPO"
    exec caffeinate -i -s "$REPO/.venv/bin/python" -m msle.dashboard --port "$PORT"
    ;;
  install)
    mkdir -p "$HOME/Library/LaunchAgents" "$REPO/data"
    sed -e "s#__REPO__#$REPO#g" -e "s#__PORT__#$PORT#g" "$REPO/scripts/$LABEL.plist" > "$PLIST"
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$PLIST"
    echo "installed $PLIST -> http://127.0.0.1:$PORT (logs: $REPO/data/dashboard.log)"
    ;;
  uninstall)
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "removed $LABEL"
    ;;
  mql5)
    [ -d "$MT5/Indicators" ] || { echo "MT5 for macOS not found at: $MT5" >&2; exit 1; }
    cp "$REPO/mql5/MSLE_Export.mq5" "$MT5/Indicators/MSLE_Export.mq5"
    echo "copied to $MT5/Indicators: open MetaEditor, compile MSLE_Export (F7), attach it to one chart in MT5"
    ;;
  *) echo "usage: $0 [run|install|uninstall|mql5]" >&2; exit 2 ;;
esac
