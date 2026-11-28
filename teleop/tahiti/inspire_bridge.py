"""Inspire hands through the Inspire SDK (inspire_hand_ws), in its own process.

The Inspire SDK brings its own CycloneDDS (cyclonedds 0.10.2, Python 3.10), so it
runs here, in .venv-inspire, rather than in the teleop process next to merai's DDS.
teleop_tahiti starts this and writes one JSON line per command on stdin:

    {"left": [6 angles], "right": [6 angles], "speed": 1000, "force": 1000}

Angles are the hand's 0..1000 (1000 = open), finger order little, ring, middle,
index, thumb_bend, thumb_rotation. speed / force are optional. Once a second it
prints a JSON status line: {"status": {"left": age_s | null, "right": ...}}.

Topics: rt/inspire_hand/ctrl/{l,r} out, rt/inspire_hand/state/{l,r} in. Those are
served by the Inspire driver (Headless_driver_double.py). With --driver this
process runs that driver too, talking Modbus TCP to the hands.
"""

import argparse
import json
import sys
import threading
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from inspire_sdkpy import inspire_dds, inspire_hand_defaut

SIDES = {"left": "l", "right": "r"}
ANGLE, FORCE, SPEED = 0b0001, 0b0100, 0b1000


def clip6(values, high):
    return [int(min(max(int(v), 0), high)) for v in values][:6]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--interface", default="")
    parser.add_argument("--driver", action="store_true", help="also run the Modbus TCP driver for both hands")
    parser.add_argument("--left-ip", default="192.168.123.210")
    parser.add_argument("--right-ip", default="192.168.123.211")
    args = parser.parse_args()

    if args.interface:
        ChannelFactoryInitialize(args.domain, args.interface)
    else:
        ChannelFactoryInitialize(args.domain)

    if args.driver:
        from inspire_sdkpy import inspire_sdk

        def drive(ip, lr):
            handler = inspire_sdk.ModbusDataHandler(network=args.interface or None, ip=ip, LR=lr,
                                                    device_id=1, initDDS=False)
            while True:
                handler.read()
                time.sleep(0.001)

        for side, lr in SIDES.items():
            ip = args.left_ip if side == "left" else args.right_ip
            threading.Thread(target=drive, args=(ip, lr), daemon=True).start()
            time.sleep(0.5)

    publishers, seen = {}, {}
    for side, lr in SIDES.items():
        publishers[side] = ChannelPublisher(f"rt/inspire_hand/ctrl/{lr}", inspire_dds.inspire_hand_ctrl)
        publishers[side].Init()

        def on_state(_msg, side=side):
            seen[side] = time.monotonic()
        subscriber = ChannelSubscriber(f"rt/inspire_hand/state/{lr}", inspire_dds.inspire_hand_state)
        subscriber.Init(on_state, 10)
        publishers[side + "_sub"] = subscriber   # keep a reference

    def report():
        while True:
            now = time.monotonic()
            status = {side: (round(now - seen[side], 2) if side in seen else None) for side in SIDES}
            print(json.dumps({"status": status}), flush=True)
            time.sleep(1.0)
    threading.Thread(target=report, daemon=True).start()

    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        for side in SIDES:
            if side not in msg:
                continue
            cmd = inspire_hand_defaut.get_inspire_hand_ctrl()
            cmd.angle_set = clip6(msg[side], 1000)
            mode = ANGLE
            if msg.get("force") is not None:
                cmd.force_set = clip6([msg["force"]] * 6, 3000)
                mode |= FORCE
            if msg.get("speed") is not None:
                cmd.speed_set = clip6([msg["speed"]] * 6, 1000)
                mode |= SPEED
            cmd.mode = mode
            publishers[side].Write(cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
