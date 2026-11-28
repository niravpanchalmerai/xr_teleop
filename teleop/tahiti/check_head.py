"""Does the robot's head physically turn? Uses the head camera as the witness.

Runs the SDK's examples/03_head.py (look left, right, down, up, home) and, while
it runs, records head camera frames and the head joint readings. If the head
really turns, the picture shifts: about fx * tan(angle) pixels (about 160 px for
0.4 rad yaw). If the joints report motion but the picture does not move, the
head is not turning, whatever the drives say.

Robot in WALK_TELEOP, teleop NOT running (the demo needs the command authority).
    env -u PYTHONPATH .venv-tahiti/bin/python teleop/tahiti/check_head.py --domain-id 34
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from teleop.tahiti.robot import add_sdk_to_path  # noqa: E402


def shift(reference: np.ndarray, frame: np.ndarray) -> tuple[float, float, float]:
    """Image translation of `frame` against `reference` (px, x right / y down) and its confidence."""
    a = np.float32(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY))
    b = np.float32(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    return dx, dy, response


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain-id", type=int, default=34)
    parser.add_argument("--interface", default="wlp130s0f0")
    args = parser.parse_args()

    sdk = add_sdk_to_path()
    import merai
    from merai_manip import Camera

    robot = merai.Robot(args.interface, domain_id=args.domain_id, low_rate=True)
    robot.connect(timeout=8.0)
    print(f"robot mode: {robot.mode()}")
    samples = []          # (t, yaw, pitch, frame)
    stop = threading.Event()

    def record(cam):
        while not stop.is_set():
            try:
                frame = cam.color(timeout=1.0, new=True)
                js = robot.joint_state(max_age=0.5)
            except Exception:
                continue
            samples.append((time.monotonic(), float(js.at("head_yaw_joint").position),
                            float(js.at("head_pitch_joint").position), frame))
            time.sleep(0.1)

    with Camera(color=True, depth=False) as cam:
        recorder = threading.Thread(target=record, args=(cam,), daemon=True)
        recorder.start()
        time.sleep(1.0)
        env = dict(os.environ, MERAI_DOMAIN_ID=str(args.domain_id), MERAI_INTERFACE=args.interface)
        env.pop("PYTHONPATH", None)
        print("running examples/03_head.py ...")
        demo = subprocess.run([sys.executable, str(sdk / "examples" / "03_head.py")], env=env, cwd=sdk)
        time.sleep(1.0)
        stop.set()
        recorder.join(timeout=2.0)

    if len(samples) < 10:
        print(f"only {len(samples)} camera frames recorded: is the camera on?")
        return 2
    reference = samples[0][3]
    fx = 387.0
    rows, moved_joint, moved_image = [], 0.0, 0.0
    for t, yaw, pitch, frame in samples:
        dx, dy, conf = shift(reference, frame)
        rows.append((t - samples[0][0], yaw, pitch, dx, dy, conf))
        moved_joint = max(moved_joint, abs(yaw), abs(pitch))
        moved_image = max(moved_image, abs(dx), abs(dy))
    print(f"\n{'t s':>5} {'yaw':>6} {'pitch':>6} {'img dx':>7} {'img dy':>7}  expected |dx| for this yaw")
    for t, yaw, pitch, dx, dy, conf in rows[::3]:
        print(f"{t:5.1f} {yaw:+6.2f} {pitch:+6.2f} {dx:+7.0f} {dy:+7.0f}  {fx * np.tan(abs(yaw)):5.0f}")
    print(f"\ndemo exit code {demo.returncode}; largest joint angle {moved_joint:.2f} rad, "
          f"largest picture shift {moved_image:.0f} px (expected about {fx * np.tan(moved_joint):.0f})")
    if moved_joint < 0.1:
        print("RESULT: the head joints did not report motion: the robot did not take the head commands.")
    elif moved_image < 0.25 * fx * np.tan(moved_joint):
        print("RESULT: the joints report motion but the picture barely moved: the head is NOT physically turning.")
    else:
        print("RESULT: the picture moved with the joints: the head IS physically turning.")
        # A turn (yaw) should move the picture sideways (dx), a nod (pitch) up/down (dy).
        a = np.array(rows)
        yaw_x, yaw_y = (abs(np.corrcoef(a[:, 1], a[:, k])[0, 1]) for k in (3, 4))
        pitch_x, pitch_y = (abs(np.corrcoef(a[:, 2], a[:, k])[0, 1]) for k in (3, 4))
        if yaw_y > yaw_x and pitch_x > pitch_y:
            print("AXES: SWAPPED. head_yaw_joint nods the head and head_pitch_joint turns it "
                  "(teleop default --head-axes swapped is right for this robot).")
        elif yaw_x > yaw_y and pitch_y > pitch_x:
            print("AXES: normal. head_yaw_joint turns, head_pitch_joint nods: run teleop with --head-axes normal.")
        else:
            print("AXES: unclear from this run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
