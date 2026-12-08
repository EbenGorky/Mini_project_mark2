#!/usr/bin/env bash
# Start the POV camera simulator (MJPEG stream at localhost:4000)

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/venv/bin/python"

if [ ! -f "$VENV" ]; then
    echo "[ERROR] Virtual environment not found. Run: python3 -m venv venv && venv/bin/pip install opencv-python"
    exit 1
fi

echo "Starting POV Camera Simulator..."
echo "  Stream  : http://localhost:4000/stream"
echo "  Controls: http://localhost:4000/"
echo ""

cd "$SCRIPT_DIR"
nohup "$VENV" simulator/server.py "$@" > /tmp/helmet_simulator.log 2>&1 &
SIM_PID=$!
echo $SIM_PID > /tmp/helmet_simulator.pid
echo "Simulator started (PID: $SIM_PID)"
echo "Log: /tmp/helmet_simulator.log"
echo "Stop: ./stop_simulator.sh"
