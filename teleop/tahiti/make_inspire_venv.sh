#!/usr/bin/env bash
# Builds .venv-inspire for --hand-backend inspire: the Inspire SDK (inspire_hand_ws)
# with its pinned CycloneDDS 0.10.2, kept apart from merai's DDS in .venv-tahiti.
set -euo pipefail
WS="${1:-$HOME/Documents/inspire_hand_ws}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON310:-$(command -v python3.10)}"
"$PY" -m venv "$REPO/.venv-inspire"
PIP="env -u PYTHONPATH $REPO/.venv-inspire/bin/pip"
$PIP install -q "cyclonedds==0.10.2" "numpy<2" "pymodbus==3.6.9" pyserial opencv-python-headless PyQt5 pyqtgraph colorcet
$PIP install -q --no-deps -e "$WS/unitree_sdk2_python" -e "$WS/inspire_hand_sdk"
echo "ok: $REPO/.venv-inspire"
