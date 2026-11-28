#!/usr/bin/env python3
"""Check which way the left wrist's pitch and yaw joints physically move.

hardware.yaml gives them the opposite ranges from the right wrist, so their
drives may be swapped. Run this before using --left-wrist in teleop_tahiti.py.

Robot on the crane, in WALK_TELEOP. Each joint moves 0.15 rad and back, slowly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from teleop.tahiti.robot import add_sdk_to_path

add_sdk_to_path()

from merai_manip import UpperBody

MOVES = (
    ("left_wrist_pitch_joint", "the palm should NOD (tip up or down)"),
    ("left_wrist_yaw_joint", "the palm should SWING SIDEWAYS (toward the thumb or little finger)"),
)

with UpperBody(max_speed=0.3) as robot:
    for joint, expected in MOVES:
        input(f"\nPress Enter to move {joint}: {expected} ")
        start = robot.joints()[joint]
        robot.move({joint: start + 0.15}, duration=1.5)
        robot.move({joint: start}, duration=1.5)

print("\nBoth matched: --left-wrist is safe to use.")
print("Nod and swing reversed: the drives are swapped. Fix hardware.yaml on the robot and keep --left-wrist off.")
