"""Does each real wrist joint turn the way the robot model says? Watch the robot and compare.

Puts both arms in a simple pose (upper arm hanging, elbow bent 90 deg so the forearm points
forward, hand in the handshake pose: thumb up, palm facing in), then moves ONE wrist joint
at a time by +0.3 rad and back, printing what the model says you should see. A joint that
moves the other way is wired / configured opposite to the model, which makes teleop move
that part of the hand the wrong way.

Robot in WALK_TELEOP, standing clear, teleop NOT running (this needs the command authority).
    env -u PYTHONPATH .venv-tahiti/bin/python teleop/tahiti/check_wrists.py --domain-id 34
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from teleop.tahiti.robot import add_sdk_to_path  # noqa: E402

# From the URDF at this pose (wrist frames aligned with the pelvis: x forward, y left, z up).
EXPECT = {   # for a POSITIVE angle; a negative one goes the other way
    "roll": ("the hand twists: THUMB tips toward the robot's RIGHT", "the hand twists: THUMB tips toward the robot's LEFT"),
    "pitch": ("the hand bends: FINGERS tip DOWN", "the hand bends: FINGERS tip UP"),
    "yaw": ("the hand bends: FINGERS swing toward the robot's LEFT", "the hand bends: FINGERS swing toward the robot's RIGHT"),
}
POSE = {f"{side}_{joint}": value for side in ("right", "left")
        for joint, value in (("shoulder_pitch_joint", 0.0), ("shoulder_roll_joint", 0.0),
                             ("shoulder_yaw_joint", 0.0), ("elbow_joint", 0.0),
                             ("wrist_roll_joint", 0.0), ("wrist_pitch_joint", 0.0), ("wrist_yaw_joint", 0.0))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain-id", type=int, default=34)
    parser.add_argument("--interface", default="wlp130s0f0")
    parser.add_argument("--joints", default="right_roll,right_pitch,right_yaw,left_roll,left_pitch,left_yaw",
                        help="which wrist joints, e.g. right_yaw")
    parser.add_argument("--angles", default="0.3",
                        help="rad, comma separated, each one from straight and back, e.g. 0.3,-0.3,0.6,-0.6 "
                             "to compare both directions (limits: roll 2.6, pitch 0.5, yaw 1.0)")
    parser.add_argument("--camera", action="store_true",
                        help="tilt the head down and save a head-camera frame before and after each move, to "
                             "~/.cache/xr_teleoperate/check_wrists-<time>/ (so the direction can be read off the pictures)")
    args = parser.parse_args()
    angles = [float(a) for a in args.angles.split(",")]
    joints = [j.strip().split("_", 1) for j in args.joints.split(",")]
    add_sdk_to_path()
    from merai_manip import UpperBody

    cam, shots = None, None
    if args.camera:
        from merai_manip import Camera
        import cv2
        shots = Path.home() / ".cache" / "xr_teleoperate" / time.strftime("check_wrists-%Y%m%d-%H%M%S")
        shots.mkdir(parents=True, exist_ok=True)
        cam = Camera(color=True, depth=False).start()

    def snap(label):
        if cam is not None:
            time.sleep(0.5)
            cv2.imwrite(str(shots / f"{label}.jpg"), cam.color(timeout=2.0, new=True)[:, :, ::-1])

    with UpperBody(interface=args.interface, domain_id=args.domain_id, max_speed=0.5) as ub:
        print("arms to the test pose: forearms forward, thumbs up ...", flush=True)
        ub.move(POSE)
        if cam is not None:
            ub.look(0.0, 0.4)          # hands into the camera's view
        time.sleep(1.0)
        for side, joint in joints:
            name = f"{side}_wrist_{joint}_joint"
            for angle in angles:
                print(f"\n{side.upper()} wrist {joint} {angle:+.2f} rad ({angle * 57.3:+.0f} deg): expect "
                      f"{EXPECT[joint][0 if angle > 0 else 1]}", flush=True)
                time.sleep(1.5)
                snap(f"{side}_{joint}_{angle:+.2f}_before")
                ub.move({name: angle}, duration=1.5)
                time.sleep(2.0)
                snap(f"{side}_{joint}_{angle:+.2f}_after")
                try:
                    reached = ub.joints()[name]
                    print(f"   robot reports {reached:+.2f} rad ({reached * 57.3:+.0f} deg)", flush=True)
                except Exception as e:   # a Wi-Fi gap in the joint data: the move itself still ran
                    print(f"   (no reading: {e.__class__.__name__})", flush=True)
                ub.move({name: 0.0}, duration=1.5)
        print("\nback home", flush=True)
        ub.home()
    if cam is not None:
        cam.stop()
        print(f"\nframes in {shots}/")
    print("\nFor each joint: did it move as expected, or the opposite way? Tell Claude which ones were opposite.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
