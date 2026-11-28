"""Tahiti D1 on the merai SDK: finds the SDK and builds the IK model from the URDF.

Limits, the READY pose and the WALK_TELEOP contract are read from the SDK's
robot config (pico/config), never copied here, so they cannot drift from the
robot. Only the kinematics come from tahiti_d1.urdf.
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = REPO_ROOT / "tahiti_d1" / "tahiti_d1.urdf"
DEFAULT_SDK = REPO_ROOT.parent / "manipulation" / "merai_sdk2"

# Hand point on *_wrist_yaw_link: the wrist pivot, where the pitch and yaw axes cross on
# the forearm axis (the URDF places both wrist_yaw frames 30.5 mm above it; the SDK's own
# MJCF mirrors the right one, so its +0.0305 must not be reused with this URDF).
# The Vision Pro's wrist pose is at your wrist pivot, so the robot's must be too. It was
# 50 mm into the hand: turning your hand about your wrist then swung the robot's wrist
# the other way, 1.9 cm outward for a 0.4 rad inward turn (seen on the robot, 2026-11-27).
HAND_SITE = {"right": [0.0, 0.0, -0.0305], "left": [0.0, 0.0, -0.0305]}

# All six wrist joints are driven since merai_sdk2 b2b6c2b (tahiti-d1-004, 2026-11-24):
# wrist limits = URDF and left_wrist_roll back in service. --hold-left-wrist holds the
# left wrist at home (the arm then follows hand position plus forearm roll only if
# the roll is free).
LEFT_WRIST_JOINTS = ("left_wrist_pitch_joint", "left_wrist_yaw_joint")

# Vision Pro hand data arrives over Wi-Fi with more jitter than the Pico link.
HAND_STALE_S = 0.2
# The SDK ends teleop after 0.5 s without the robot's joint state. Over this robot's Wi-Fi the
# joint data gaps that long about once a minute even with no video (90 s, 2026-11-28: 447,
# 477, 1155 ms), which kept aborting sessions. 1.5 s rides those out (user's decision,
# 2026-11-28). The robot does not depend on it: its policy holds, then brings the arms home,
# 250 ms after fresh targets stop, and the tilt check, leash and drift guard are unchanged.
JOINT_STATE_ABORT_S = 1.5
WRIST_MAX_VEL = None       # rad/s cap for the wrist joints only (--wrist-max-vel); None: arm speed

# The SDK's IK has no collision shapes for these links, and in simulation the
# arms ran into them. Each gets a box fitted to its URDF mesh.
EXTRA_COLLISION_LINKS = ("head_pitch_link", "left_hip_pitch_link", "right_hip_pitch_link",
                         "left_hip_roll_link", "right_hip_roll_link")
BOX_MIN_DISTANCE = 0.01        # m
BOX_DETECTION_DISTANCE = 0.10  # m


def add_sdk_to_path() -> Path:
    """Make merai, merai_manip and merai_teleop importable."""
    sdk = Path(os.environ.get("MERAI_SDK2", DEFAULT_SDK)).expanduser().resolve()
    if not (sdk / "merai_manip").is_dir() or not (sdk / "pico" / "teleop" / "merai_teleop").is_dir():
        raise RuntimeError(f"merai_sdk2 not found at {sdk}; set MERAI_SDK2 to its path")
    for path in (sdk / "pico" / "teleop", sdk):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return sdk


HAND_FINGERS = ("thumb", "index", "middle", "ring", "little")


def is_finger_joint(name: str) -> bool:
    return name.split("_")[0] in ("left", "right") and name.split("_")[1] in HAND_FINGERS


def write_kinematic_urdf(path: Path, *, fingers: bool = False) -> None:
    """The URDF without meshes: the IK needs only kinematics and limits.

    The Inspire fingers are welded unless fingers=True: the arm IK must not
    move them. Mimic tags are dropped; fingers.urdf_angles fills those joints in.
    """
    tree = ET.parse(URDF_PATH)
    root = tree.getroot()
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for element in link.findall(tag):
                link.remove(element)
    for joint in root.findall("joint"):
        for mimic in joint.findall("mimic"):
            joint.remove(mimic)
        if not fingers and is_finger_joint(joint.get("name", "")):
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics"):
                for element in joint.findall(tag):
                    joint.remove(element)
    # Keep every link as its own body: the IK looks wrist and torso links up by name.
    mujoco_tag = ET.SubElement(root, "mujoco")
    ET.SubElement(mujoco_tag, "compiler", {"fusestatic": "false", "balanceinertia": "true"})
    tree.write(path)


def _add_collision_boxes(spec) -> None:
    import mujoco
    import trimesh
    from merai_teleop.model import COLLISION_GROUP

    for link in EXTRA_COLLISION_LINKS:
        low, high = trimesh.load(URDF_PATH.parent / "meshes" / f"{link}.STL", force="mesh").bounds
        geom = spec.body(link).add_geom()
        geom.name = f"{link}_box"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = (high - low) / 2.0
        geom.pos = (high + low) / 2.0
        geom.contype = 1      # mink ignores pairs that cannot collide
        geom.conaffinity = 1
        geom.group = COLLISION_GROUP
        geom.density = 0.0


def build_tahiti(*, waist: bool = False, left_wrist: bool = True, left_wrist_roll: bool = True):
    """Return (TeleopConfig, IKModel) for WALK_TELEOP, with the URDF as kinematics."""
    from merai_teleop.config import load_config, walk_teleop_config
    from merai_teleop.model import build_ik_model

    cfg = walk_teleop_config(load_config())
    raw = copy.deepcopy(cfg.raw)
    raw["model"]["hand_site_pos"] = copy.deepcopy(HAND_SITE)
    raw["state"]["pico_stale_s"] = HAND_STALE_S
    raw["state"]["joint_state_abort_s"] = JOINT_STATE_ABORT_S

    held = set()
    if not waist:
        held.add("waist_yaw_joint")
    if not left_wrist:
        held.update(LEFT_WRIST_JOINTS)
    if not left_wrist_roll:
        held.add("left_wrist_roll_joint")
    ik_joints = [name for name in cfg.ik_joints if name not in held]

    with tempfile.TemporaryDirectory(prefix="tahiti_ik_") as tmp:
        urdf = Path(tmp) / "tahiti_d1_kinematics.urdf"
        write_kinematic_urdf(urdf)
        cfg = replace(cfg, raw=raw, ik_joints=ik_joints, model_path=urdf, meshdir=Path(tmp))
        ik_model = build_ik_model(cfg, ik_joints, customize=_add_collision_boxes)
    return cfg, ik_model


def build_controller(cfg, ik_model, sink, *, arms: tuple[str, ...], vel_scale: float,
                     mapping: str, left_wrist: bool = True, wrist_max_vel: float | None = WRIST_MAX_VEL):
    """The teleop controller. The simulator and the real robot both use this."""
    import mink
    from merai_teleop.controller import Options, TeleopController

    if wrist_max_vel is not None:
        # The wrist joints alone are slowed (rad/s, whatever --vel-scale says): smoother, but
        # later. Simulated with realistic lag (2026-11-27), 0.8 rad/s cut wrist acceleration
        # 25-35% and cost 3-8 deg of tracking (bend 4 -> 12 deg, twist 12 -> 14, mixed 10 -> 18).
        raw = copy.deepcopy(cfg.raw)
        limits = raw["ik"]["max_vel"]
        limits["wrist"] = min(float(limits["wrist"]), wrist_max_vel / vel_scale)
        cfg = replace(cfg, raw=raw)

    ctl = TeleopController(cfg, ik_model, sink, Options(
        arms=arms, orientation=True, vel_scale=vel_scale, phase=2,
        clutch="latch", mapping=mapping, posture=False))
    ctl.toggle_name = "[r]"
    if mapping == "direct":
        from .clutch import GlideClutch

        for side, clutch in ctl.clutch.items():
            ctl.clutch[side] = GlideClutch(side, clutch.lim, ctl.ik, ctl.op)

    # These boxes get their own, smaller margin: the hands rest 13 mm from the hip
    # boxes at READY, and the SDK's 40 mm margin would shove them away on engage.
    boxes = [f"{link}_box" for link in EXTRA_COLLISION_LINKS]
    pairs = [([f"{side}_hand_c", f"{side}_wrist_c", f"{side}_forearm_c"], boxes)
             for side in ("right", "left")]
    ctl.ik.limits.append(mink.CollisionAvoidanceLimit(
        ik_model.model, geom_pairs=pairs,
        minimum_distance_from_collisions=BOX_MIN_DISTANCE,
        collision_detection_distance=BOX_DETECTION_DISTANCE))
    ik_model.collision_pairs.extend(pairs)

    if not left_wrist and "left" in arms:
        # With left wrist pitch/yaw held, the hand can still roll about the forearm
        # (wrist x). Following the other two axes would bend the whole arm instead.
        task = ctl.ik.frame_tasks["left"]
        roll_only = np.zeros(3)
        if "left_wrist_roll_joint" in cfg.ik_joints:
            roll_only[0] = float(np.max(ctl.ik.frame_tasks["right"].orientation_cost))
        task.set_orientation_cost(roll_only)
    return ctl
