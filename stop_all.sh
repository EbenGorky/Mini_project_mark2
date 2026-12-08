#!/usr/bin/env bash
echo "Stopping all Helmet Vision services..."
bash "$(dirname "${BASH_SOURCE[0]}")/stop_simulator.sh" 2>/dev/null || true
pkill -f "vision/app.py" 2>/dev/null && echo "Vision app stopped." || true
echo "Done."
