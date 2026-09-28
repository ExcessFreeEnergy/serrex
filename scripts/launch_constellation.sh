#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
PUFFER_DIR="/home/gauss/code/pufferlib"

echo "============================================================"
echo "  PROJECT NOYER: Launching Constellation Algebraic Radar   "
echo "============================================================"

# Update cache data with latest Noyer homotopy trajectories
uv run python "$SCRIPT_DIR/constellation_bridge.py" --out "$PUFFER_DIR/resources/constellation/experiments.json"

# Launch seethestars
cd "$PUFFER_DIR"
if [ ! -f "seethestars" ]; then
    echo "Building constellation binary..."
    source .venv/bin/activate
    ./build.sh constellation --fast
fi

echo "Launching Constellation radar..."
echo "Tip: Select X = env/lambda_param and Y = policy/entropy to view the algebraic radar screen!"
./seethestars
