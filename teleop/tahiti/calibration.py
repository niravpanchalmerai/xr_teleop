"""One-pose operator calibration for the direct mapping.

The Vision Pro tracks the head and hands but not the shoulders or elbows. With
both arms stretched straight forward, the wrists reveal the operator's shoulder
height, shoulder width and arm length, so the operator's arm can be scaled onto
the robot's. That pose also matches the robot's wrist frames, which gives the
wrist an absolute reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UP = np.array([0.0, 1.0, 0.0])
SHOULDER_BEHIND_EYES = 0.09    # m, typical adult
# Standard body proportions, as fractions of standing height, used until a
# stretch pose is measured: eyes, eyes-to-shoulders, half shoulder width, arm.
EYES_OF_HEIGHT, DROP_OF_HEIGHT, HALF_WIDTH_OF_HEIGHT, ARM_OF_HEIGHT = 0.936, 0.118, 0.109, 0.332
DEFAULT_HEIGHT = 1.72          # m, when the eye height does not look like standing
REACH_FRACTION = 0.97          # keep the robot's arm just short of a locked elbow
STRETCH_HINT = "Stretch both arms straight forward at shoulder height, palms down."


# The robot's hand at zero wrist angles is a handshake: fingers forward, thumb up,
# palm facing in (Inspire hand on the Tahiti wrist; thumb tip 86 mm above the wrist
# axis, little finger 71 mm below). A WebXR wrist has -Z toward the fingers and +Y out
# of the back of the hand, so palm down reads as the heading frame; the handshake is
# that frame rolled about the forearm (+Z) by -90 deg for the right hand, +90 for the
# left (measured on the Vision Pro 2026-11-26: -1.26 / +1.39 rad in that pose).
HANDSHAKE_ROLL = {"right": -np.pi / 2.0, "left": np.pi / 2.0}


def hand_reference(heading: np.ndarray, side: str) -> np.ndarray:
    c, s = np.cos(HANDSHAKE_ROLL[side]), np.sin(HANDSHAKE_ROLL[side])
    return heading @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class OperatorPose:
    head: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    half_width: float         # shoulder centre to each shoulder, m
    shoulder_drop: float      # shoulders relative to the eyes (negative = below), m
    arm_length: float         # shoulder to wrist, m
    wrists: dict[str, np.ndarray] | None   # wrist reference (XR frame); None: relative rotation only
    measured_wrists: dict[str, np.ndarray] | None = None   # what the wrists read at calibration (log only)

    @property
    def shoulder_mid(self) -> np.ndarray:
        return self.head + UP * self.shoulder_drop - self.forward * SHOULDER_BEHIND_EYES

    def hand_reference(self, side: str) -> np.ndarray:
        """Your wrist (XR frame) in the pose that maps to the robot's straight hand."""
        return hand_reference(self.yaw_rotation, side)

    @property
    def yaw_rotation(self) -> np.ndarray:
        """Head-like frame with only the heading: x right, y up, -z forward."""
        return np.column_stack([self.right, UP, -self.forward])


def _heading(head: np.ndarray) -> np.ndarray | None:
    forward = -head[:3, 2].copy()
    forward[1] = 0.0
    norm = np.linalg.norm(forward)
    return forward / norm if norm >= 0.2 else None


def estimate(head: np.ndarray, previous: OperatorPose | None = None) -> OperatorPose:
    """Your body from the headset alone: the last measured proportions, else standard ones."""
    forward = _heading(head)
    if forward is None:
        forward = previous.forward if previous is not None else np.array([0.0, 0.0, -1.0])
    if previous is not None:
        half_width, drop, arm = previous.half_width, previous.shoulder_drop, previous.arm_length
    else:
        eyes = float(head[1, 3])
        height = eyes / EYES_OF_HEIGHT if 1.45 <= eyes <= 2.0 else DEFAULT_HEIGHT
        half_width, drop, arm = HALF_WIDTH_OF_HEIGHT * height, -DROP_OF_HEIGHT * height, ARM_OF_HEIGHT * height
    pose = OperatorPose(head=head[:3, 3].copy(), forward=forward, right=np.cross(forward, UP),
                        half_width=half_width, shoulder_drop=drop, arm_length=arm, wrists=None)
    # An absolute wrist reference without a pose: your handshake hand (see
    # HANDSHAKE_ROLL) is the robot's straight hand. Without this the wrist followed only
    # rotation since the start, so a twisted hand at the start stayed a twisted robot hand.
    pose.wrists = {side: pose.hand_reference(side) for side in ("left", "right")}
    return pose


def wrist_offsets_deg(pose: OperatorPose) -> dict[str, float]:
    """How far each measured wrist was from the handshake pose (the robot's straight hand)."""
    if pose.measured_wrists is None:
        return {}
    return {side: float(np.degrees(np.arccos(np.clip((np.trace(pose.hand_reference(side).T @ R) - 1.0) / 2.0,
                                                      -1.0, 1.0))))
            for side, R in pose.measured_wrists.items()}


def measure(head: np.ndarray, left: np.ndarray, right: np.ndarray) -> tuple[OperatorPose | None, str | None]:
    """Read the calibration pose from 4x4 poses, or say what is wrong with it."""
    forward = _heading(head)
    if forward is None:
        return None, "Look straight ahead."
    side = np.cross(forward, UP)
    relative = {name: T[:3, 3] - head[:3, 3] for name, T in (("left", left), ("right", right))}
    lateral = {name: float(p @ side) for name, p in relative.items()}
    depth = {name: float(p @ forward) for name, p in relative.items()}
    height = {name: float(p[1]) for name, p in relative.items()}
    spacing = lateral["right"] - lateral["left"]
    if not (0.20 <= spacing <= 0.75 and lateral["right"] > 0 > lateral["left"]
            and all(0.35 <= d <= 0.95 for d in depth.values())
            and all(-0.55 <= h <= -0.05 for h in height.values())
            and abs(depth["left"] - depth["right"]) <= 0.08
            and abs(height["left"] - height["right"]) <= 0.08):
        return None, STRETCH_HINT
    return OperatorPose(
        head=head[:3, 3].copy(), forward=forward, right=side, half_width=spacing / 2.0,
        shoulder_drop=float(np.mean(list(height.values()))),
        arm_length=float(np.mean(list(depth.values()))) + SHOULDER_BEHIND_EYES,
        # The reference is the handshake pose for this heading, not the wrists as held:
        # the refit is silent and the palms may be anywhere. What they read is kept for the log.
        wrists={name: hand_reference(np.column_stack([side, UP, -forward]), name) for name in ("left", "right")},
        measured_wrists={"left": left[:3, :3].copy(), "right": right[:3, :3].copy()}), None


def apply_to_controller(ctl, pose: OperatorPose) -> float:
    """Point the direct mapping at this operator. Returns robot/operator arm scale."""
    # Measured once at READY by each clutch, so it does not drift with the current pose.
    robot_arm = np.mean([ctl.clutch[side].arm_length for side in ("right", "left")])
    scale = float(np.clip(REACH_FRACTION * robot_arm / pose.arm_length, 0.8, 1.6))

    # The SDK measures the operator's shoulder from a neck point below the eyes.
    neck = np.asarray(ctl.cfg.section("retarget")["direct"]["neck_from_eyes"], dtype=float)
    neck_right, neck_up, neck_forward = neck[0], neck[1], -neck[2]
    for side, sign in (("right", 1.0), ("left", -1.0)):
        clutch = ctl.clutch[side]
        clutch.lim.direct_scale = scale
        clutch.lim.human_shoulder = np.array([-SHOULDER_BEHIND_EYES - neck_forward,
                                              -(sign * pose.half_width - neck_right),
                                              pose.shoulder_drop - neck_up])
        clutch.set_reference(None if pose.wrists is None else pose.wrists[side])
    return scale
