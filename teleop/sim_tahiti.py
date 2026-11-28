#!/usr/bin/env python3
"""Test the Tahiti D1 teleop in a browser. Never connects to the robot."""

import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teleop.tahiti.robot import add_sdk_to_path

add_sdk_to_path()

from teleop.tahiti.sim import main

if __name__ == "__main__":
    sys.exit(main())
