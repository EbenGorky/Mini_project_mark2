#!/usr/bin/env bash
PID_FILE="/tmp/helmet_simulator.pid"
if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    kill "$PID" 2>/dev/null && echo "Simulator stopped (PID: $PID)" || echo "Already stopped."
    rm -f "$PID_FILE"
else
    pkill -f "simulator/server.py" 2>/dev/null && echo "Simulator stopped." || echo "Simulator not running."
fi
