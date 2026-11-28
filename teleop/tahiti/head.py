"""The robot's head follows the operator's head (yaw and pitch).

Angles are measured from the heading fixed at calibration, so turning your head
left turns the robot's head left; turning your whole body has the same effect.
While teleop is not following (or the headset is not tracking), the target eases
back to straight ahead. merai_policy also clamps to its trained range and slews
at <= 2 rad/s; this adds smoothing so tracking jitter does not shake the camera.

Swapped head drives (tahiti-d1-004, measured 2026-11-25 with check_head.py through
the head camera): the joint named head_yaw_joint nods the head (+ = down) and
head_pitch_joint turns it (+ = left). With swapped=True each motion is sent to the
joint that really makes it. Internally YAW / PITCH mean the motion (turn / nod);
update() returns targets keyed by the joint to command.
"""

from __future__ import annotations

import numpy as np

from .calibration import UP

YAW, PITCH = "head_yaw_joint", "head_pitch_joint"
SMOOTH_S = 0.12          # low-pass time constant
MAX_SPEED = 1.5          # rad/s, under the policy's 2.0
DEADBAND = np.radians(1.0)
LIMIT_MARGIN = 0.03      # rad inside the WALK_TELEOP limits


class HeadFollower:
    def __init__(self, cfg, *, swapped: bool = False) -> None:
        # motion -> the joint that physically makes it
        self.drive = {YAW: PITCH, PITCH: YAW} if swapped else {YAW: YAW, PITCH: PITCH}
        self._index = {motion: cfg.index(joint) for motion, joint in self.drive.items()}
        lo, hi = cfg.margin_limits()
        trained = getattr(cfg, "trained_range", {}) or {}
        self.limits = {}
        for motion, joint in self.drive.items():
            i = cfg.index(joint)
            low, high = float(lo[i]), float(hi[i])
            if joint in trained:
                low, high = max(low, trained[joint][0]), min(high, trained[joint][1])
            self.limits[motion] = (low + LIMIT_MARGIN, high - LIMIT_MARGIN)
        self.home = {motion: float(cfg.ready_pose[i]) for motion, i in self._index.items()}
        self.forward: np.ndarray | None = None
        self.target = dict(self.home)
        self.command = dict(self.home)
        self._last_t: float | None = None
        self.operator: dict[str, float] | None = None

    def set_forward(self, forward: np.ndarray) -> None:
        """The operator's straight-ahead (horizontal, in the headset's y-up frame)."""
        f = np.asarray(forward, dtype=float).copy()
        f[1] = 0.0
        n = np.linalg.norm(f)
        if n > 1e-6:
            self.forward = f / n

    def angles(self, head: np.ndarray) -> dict[str, float] | None:
        """(yaw +left, pitch +down) of a headset pose relative to the calibrated forward."""
        if self.forward is None or head is None or not np.all(np.isfinite(head)) or not np.any(head):
            return None
        look = -np.asarray(head, dtype=float)[:3, 2]
        n = np.linalg.norm(look)
        if n < 1e-6:
            return None
        look /= n
        flat = look - UP * (look @ UP)
        if np.linalg.norm(flat) < 1e-3:
            return None
        flat /= np.linalg.norm(flat)
        yaw = float(np.arctan2(np.cross(self.forward, flat) @ UP, self.forward @ flat))
        pitch = float(-np.arcsin(np.clip(look @ UP, -1.0, 1.0)))
        return {YAW: yaw, PITCH: pitch}

    def update(self, head: np.ndarray | None, following: bool, now: float) -> dict[str, float]:
        """Next head command. `following`: teleop is driving and the headset is tracked."""
        dt = 0.0 if self._last_t is None else min(max(now - self._last_t, 0.0), 0.1)
        self._last_t = now
        wanted = self.angles(head) if following else None
        self.operator = self.angles(head)   # unclamped, for the log
        if wanted is None:
            wanted = self.home
        for name, value in wanted.items():
            low, high = self.limits[name]
            value = float(np.clip(value + self.home[name], low, high)) if wanted is not self.home else value
            if abs(value - self.target[name]) > DEADBAND or wanted is self.home:
                self.target[name] = value
        alpha = 1.0 - np.exp(-dt / SMOOTH_S) if dt > 0 else 0.0
        for name in (YAW, PITCH):
            step = alpha * (self.target[name] - self.command[name])
            step = float(np.clip(step, -MAX_SPEED * dt, MAX_SPEED * dt))
            self.command[name] += step
        return {self.drive[motion]: value for motion, value in self.command.items()}

    def measured(self, q: np.ndarray) -> dict[str, float]:
        """The head's actual turn (YAW, +left) and nod (PITCH, +down) from measured joints."""
        return {motion: float(q[i]) for motion, i in self._index.items()}
