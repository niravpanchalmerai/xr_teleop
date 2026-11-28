"""Vision Pro finger tracking -> Inspire FTP hand (6 motors per hand).

WebXR gives 25 joint positions per hand. From them come four finger curls, a
thumb bend and a thumb rotation, the six things the Inspire hand can do. The
result goes out in two forms: URDF joint angles (with the mimic joints filled
in) for the simulator, and the hand's own 0..1000 angles for merai_manip.Hands.

Ranges below are typical adult values. Widen or narrow them if the robot's
fingers close too early or never fully close.
"""

from __future__ import annotations

import numpy as np

# WebXR joint indices: wrist, then 4 thumb joints, then 5 per finger
# (metacarpal, proximal, intermediate, distal, tip).
WRIST = 0
THUMB = (1, 2, 3, 4)
FINGER_JOINTS = {"index": (5, 6, 7, 8, 9), "middle": (10, 11, 12, 13, 14),
                 "ring": (15, 16, 17, 18, 19), "little": (20, 21, 22, 23, 24)}

# URDF limits (rad) from FTP_*_hand.urdf.
FINGER_MAX = 1.4381
THUMB_BEND_MAX = 0.5864
THUMB_ROT_MAX = 1.1641
MIMIC = {"finger_2": 1.0843, "thumb_3": 0.8024, "thumb_4": 0.9487}

# Your motion (rad) that maps to the robot's open .. closed.
FINGER_CURL = (0.35, 2.6)        # bend at the knuckle + middle joint
THUMB_BEND = (0.25, 1.1)         # bend at the thumb's two outer joints
THUMB_ROTATION = (0.35, 1.25)    # thumb swung from beside the palm to under it

# merai_manip.Hands order.
INSPIRE_ORDER = ("little", "ring", "middle", "index", "thumb_bend", "thumb_rotation")
MAX_RATE = {"finger": 6.0, "thumb": 4.0}   # rad/s, keeps a tracking glitch from snapping a finger
SMOOTHING_S = 0.05

# Stop gesture while the fingers are teleoperated: a thumb-index pinch is a
# grasp, so it cannot also mean stop. Thumb on the little fingertip, index away.
STOP_TOUCH_ON_M = 0.025
STOP_TOUCH_OFF_M = 0.04
STOP_INDEX_AWAY_M = 0.06


def _bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle between segment a->b and b->c (0 = straight)."""
    u, v = b - a, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return 0.0
    return float(np.arccos(np.clip(u @ v / (nu * nv), -1.0, 1.0)))


def _fraction(value: float, span: tuple[float, float]) -> float:
    return float(np.clip((value - span[0]) / (span[1] - span[0]), 0.0, 1.0))


def valid_joints(points: np.ndarray | None) -> bool:
    """25 finite points spread like a hand, not TeleVuer's all-zero default."""
    if points is None or points.shape != (25, 3) or not np.all(np.isfinite(points)):
        return False
    size = np.linalg.norm(points[FINGER_JOINTS["middle"][-1]] - points[WRIST])
    return 0.08 < size < 0.30


def closure(points: np.ndarray, side: str) -> dict[str, float]:
    """0 (open) .. 1 (closed) for each Inspire motor, from 25 joint positions."""
    out = {}
    for name, (m, p, i, d, _) in FINGER_JOINTS.items():
        curl = _bend(points[m], points[p], points[i]) + _bend(points[p], points[i], points[d])
        out[name] = _fraction(curl, FINGER_CURL)
    t = points
    out["thumb_bend"] = _fraction(_bend(t[THUMB[0]], t[THUMB[1]], t[THUMB[2]])
                                  + _bend(t[THUMB[1]], t[THUMB[2]], t[THUMB[3]]), THUMB_BEND)

    # Palm frame from the knuckles: along the fingers, across towards the thumb,
    # and the palm normal (towards the palm side, the same for both hands).
    along = points[FINGER_JOINTS["middle"][1]] - points[WRIST]
    across = points[FINGER_JOINTS["index"][1]] - points[FINGER_JOINTS["little"][1]]
    along /= max(np.linalg.norm(along), 1e-6)
    across -= along * (across @ along)
    across /= max(np.linalg.norm(across), 1e-6)
    palmar = -np.cross(along, across) * (1.0 if side == "right" else -1.0)
    thumb = t[THUMB[1]] - t[THUMB[0]]
    thumb -= along * (thumb @ along)
    swing = float(np.arctan2(thumb @ palmar, thumb @ across))
    out["thumb_rotation"] = _fraction(swing, THUMB_ROTATION)
    return out


def urdf_angles(side: str, closed: dict[str, float]) -> dict[str, float]:
    """URDF joint name -> angle, mimic joints included."""
    q = {}
    for name in ("index", "middle", "ring", "little"):
        a = closed[name] * FINGER_MAX
        q[f"{side}_{name}_1_joint"] = a
        q[f"{side}_{name}_2_joint"] = a * MIMIC["finger_2"]
    q[f"{side}_thumb_1_joint"] = closed["thumb_rotation"] * THUMB_ROT_MAX
    bend = closed["thumb_bend"] * THUMB_BEND_MAX
    q[f"{side}_thumb_2_joint"] = bend
    q[f"{side}_thumb_3_joint"] = bend * MIMIC["thumb_3"]
    q[f"{side}_thumb_4_joint"] = bend * MIMIC["thumb_4"] * MIMIC["thumb_3"]
    return q


def inspire_angles(closed: dict[str, float]) -> list[int]:
    """merai_manip.Hands angles, 1000 = open, 0 = closed."""
    return [int(round(1000.0 * (1.0 - closed[name]))) for name in INSPIRE_ORDER]


def stop_gesture(points: np.ndarray) -> float | None:
    """Thumb-to-little-fingertip distance, or None while the index is near the thumb (a grasp)."""
    thumb, index, little = points[THUMB[3]], points[FINGER_JOINTS["index"][4]], points[FINGER_JOINTS["little"][4]]
    if np.linalg.norm(thumb - index) < STOP_INDEX_AWAY_M:
        return None
    return float(np.linalg.norm(thumb - little))


class FingerRetarget:
    """Per-hand closure, smoothed and rate-limited. Holds the last value when tracking drops."""

    def __init__(self) -> None:
        self.closed = {side: {name: 0.0 for name in INSPIRE_ORDER} for side in ("left", "right")}
        self.live = {"left": False, "right": False}
        self._t: dict[str, float] = {}

    def update(self, side: str, points: np.ndarray | None, now: float) -> dict[str, float]:
        current = self.closed[side]
        self.live[side] = valid_joints(points)
        if not self.live[side]:
            self._t.pop(side, None)
            return current
        target = closure(points, side)
        last = self._t.get(side)
        self._t[side] = now
        if last is None:
            return current
        dt = max(now - last, 1e-3)
        alpha = dt / (SMOOTHING_S + dt)
        for name, value in target.items():
            limit = MAX_RATE["thumb" if name.startswith("thumb") else "finger"] * dt / (
                THUMB_ROT_MAX if name == "thumb_rotation" else THUMB_BEND_MAX if name == "thumb_bend" else FINGER_MAX)
            step = np.clip(alpha * (value - current[name]), -limit, limit)
            current[name] = float(np.clip(current[name] + step, 0.0, 1.0))
        return current

    def open(self) -> None:
        for side in self.closed:
            self.closed[side] = {name: 0.0 for name in INSPIRE_ORDER}
            self._t.pop(side, None)
