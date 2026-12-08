#!/usr/bin/env bash
# Start the Helmet Vision safety monitor

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/venv/bin/python"

if [ ! -f "$VENV" ]; then
    echo "[ERROR] Virtual environment not found."
    echo "Run: python3 -m venv venv && venv/bin/pip install -r vision/requirements.txt"
    exit 1
fi

echo "Starting Helmet Vision Mark 2..."
echo "  Controls: F = Force active | S = Standby | Q = Quit"
echo ""

cd "$SCRIPT_DIR/vision"
"$VENV" app.py "$@"
