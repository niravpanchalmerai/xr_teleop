#!/usr/bin/env bash
# Runs the Tahiti D1 teleop in its own Python environment, ignoring any ROS
# PYTHONPATH in this shell.
#
#   ./tahiti.sh sim [flags]        test in a browser, no robot (sim --help lists the flags)
#   ./tahiti.sh [teleop flags]     teleoperate the real robot (--help lists the flags)
#   ./tahiti.sh check-left-wrist   check the left wrist axes on the robot
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/.venv-tahiti/bin/python"
[[ -x "$PY" ]] || { echo "missing $PY: see TAHITI_D1.md, Setup" >&2; exit 1; }

SCRIPT="$ROOT/teleop/teleop_tahiti.py"
if [[ "${1:-}" == "check-left-wrist" ]]; then
  shift
  SCRIPT="$ROOT/teleop/tahiti/check_left_wrist.py"
elif [[ "${1:-}" == "sim" ]]; then
  shift
  SCRIPT="$ROOT/teleop/sim_tahiti.py"
fi
exec env -u PYTHONPATH "$PY" "$SCRIPT" "$@"
