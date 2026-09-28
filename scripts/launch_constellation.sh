#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================================"
echo "  PROJECT NOYER: Launching Constellation Algebraic Radar   "
echo "============================================================"

# Update cache data with latest Noyer homotopy trajectories
uv run python "$SCRIPT_DIR/constellation_bridge.py" --out "$ROOT_DIR/resources/constellation/experiments.json"

# Launch local seethestars
if [ ! -f "$ROOT_DIR/bin/seethestars" ]; then
    echo "Building constellation binary..."
    make -C "$ROOT_DIR" bin/seethestars
fi

echo "Launching Constellation radar..."
echo "Tip: Select X = env/lambda_param and Y = policy/entropy to view the algebraic radar screen!"
cd "$ROOT_DIR"
./bin/seethestars
