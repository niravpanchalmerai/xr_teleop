"""Hand-target clutch for the direct mapping, where the robot glides to your pose."""

from __future__ import annotations

import mink
import numpy as np
from merai_teleop.frames import M_PICO_TO_ROBOT, mat_to_quat, orthonormalize, slerp_limit
from merai_teleop.retarget import ArmClutch

ELBOW_COST = 0.4          # relative to the hand position cost of 1
ELBOW_RAMP_S = 0.6
MIN_ELBOW_RADIUS = 0.04   # m; with the arm nearly straight the elbow has no real choice


class GlideClutch(ArmClutch):
    """Direct-mapping clutch: wrist reference after the glide, and an elbow estimate.

    The SDK keeps the wrist at its READY orientation while the arm glides to your
    pose. From a hands-forward start that jams the narrow wrist joints against
    their limits and pulls the hand off target. Here the orientation target follows
    the arm during the glide.

    After a calibration, your arms-forward wrist pose maps to the robot's
    arms-forward wrist pose, the identity in the pelvis frame. Without one, only
    your wrist's rotation since the end of the glide is applied.

    The headset does not track elbows. For a given shoulder and hand, the elbow can
    only lie on a circle, so the point on it nearest to "back along your forearm
    from the wrist" becomes a soft IK target.
    """

    def __init__(self, side: str, limits, ik, operator_frame) -> None:
        super().__init__(side, limits)
        self.ik = ik
        self.operator_frame = operator_frame
        self._reference: np.ndarray | None = None   # your wrist in the calibration pose, XR frame
        data = ik.configuration.data
        shoulder, elbow = data.body(f"{side}_shoulder_pitch_link").xpos, data.body(f"{side}_elbow_link").xpos
        hand = data.site(ik.ik.hand_sites[side]).xpos
        self._upper, self._lower = float(np.linalg.norm(elbow - shoulder)), float(np.linalg.norm(hand - elbow))
        self._elbow_weight = 0.0
        self._settled = False   # glided onto your pose since the last calibration
        self._elbow_task = mink.FrameTask(frame_name=f"{side}_elbow_link", frame_type="body",
                                          position_cost=0.0, orientation_cost=0.0, lm_damping=0.1)
        self._elbow_task.set_target_from_configuration(ik.configuration)
        if side in ik.arms:
            ik.add_task(self._elbow_task)

    @property
    def arm_length(self) -> float:
        """Robot shoulder to hand point, measured at READY."""
        return self._upper + self._lower

    def set_reference(self, wrist_xr: np.ndarray | None) -> None:
        """Your wrist in the calibration pose (XR frame), or None for relative rotation."""
        self._reference = None if wrist_xr is None else mat_to_quat(wrist_xr)
        self._settled = False   # a new start glides again
        if self._reference is not None and self.engaged and self.blend >= 1.0:
            self.R_c0, self.R_e0 = self.operator_frame.rot(self._reference), np.eye(3)
        elif self._reference is None:
            self._release_elbow()

    def _release_elbow(self) -> None:
        self._elbow_weight = 0.0
        self._elbow_task.set_position_cost(0.0)

    def hold(self, hand) -> None:
        self._release_elbow()
        super().hold(hand)

    def engage(self, p_c, R_c, hand) -> None:
        self._release_elbow()
        super().engage(p_c, R_c, hand)
        if self._settled and self._reference is not None and self.lim.human_shoulder is not None:
            # Re-engaging after a freeze (drift guard, stale data, re-anchor): already on your
            # pose, so no new 2 s glide; the target speed limits still smooth the step.
            self.blend = 1.0
            self.R_c0, self.R_e0 = self.operator_frame.rot(self._reference), np.eye(3)

    def _elbow_target(self, R_c: np.ndarray) -> np.ndarray | None:
        shoulder, hand = self.lim.center, self.p_tgt
        to_hand = hand - shoulder
        distance = float(np.linalg.norm(to_hand))
        if distance < 1e-3:
            return None
        axis = to_hand / distance
        along = (self._upper ** 2 - self._lower ** 2 + distance ** 2) / (2.0 * distance)
        radius_sq = self._upper ** 2 - along ** 2
        if radius_sq < MIN_ELBOW_RADIUS ** 2:
            return None
        centre = shoulder + axis * along
        fingers = R_c @ (self.operator_frame.H @ (M_PICO_TO_ROBOT @ np.array([0.0, 0.0, -1.0])))
        offset = hand - self._lower * fingers - centre
        offset -= axis * (offset @ axis)
        norm = float(np.linalg.norm(offset))
        if norm < 1e-3:
            return None
        return centre + offset / norm * np.sqrt(radius_sq)

    def _update_elbow(self, R_c: np.ndarray, dt: float) -> None:
        target = self._elbow_target(R_c)
        if target is None:
            self._release_elbow()
            return
        self._elbow_weight = min(1.0, self._elbow_weight + dt / ELBOW_RAMP_S)
        self._elbow_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.identity(), target))
        self._elbow_task.set_position_cost(ELBOW_COST * self._elbow_weight)

    def update(self, p_c, R_c, dt, neck=None) -> bool:
        gliding = self.engaged and self.lim.human_shoulder is not None and self.blend < 1.0
        R_before = self.R_tgt.copy()
        accepted = super().update(p_c, R_c, dt, neck)
        if self.engaged and self.blend >= 1.0:
            self._settled = True
        if gliding and accepted and self.engaged and self._reference is not None:
            # Absolute wrist reference: the orientation needs no glide. Head for your
            # actual wrist at the usual rate limit. (Following the IK hand here froze
            # the wrist, roll included, for as long as glides kept restarting: on the
            # real robot that was the whole session, 2026-11-26.)
            R_abs = R_c @ self.operator_frame.rot(self._reference).T
            self.R_tgt = orthonormalize(slerp_limit(R_before, R_abs, self.lim.max_ang_speed * dt))
            self.R_c0, self.R_e0 = self.operator_frame.rot(self._reference), np.eye(3)
        elif gliding and accepted and self.engaged:
            hand = self.ik.hand_pose(self.side).rotation().as_matrix()
            self.R_tgt = hand.copy()
            self.R_c0, self.R_e0 = R_c.copy(), hand.copy()
        elif accepted and self.engaged and self.blend >= 1.0 and self._reference is not None:
            self._update_elbow(R_c, dt)
        return accepted
