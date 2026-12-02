"""Walk the robot with the Thrustmaster TFRP rudder pedals while you teleoperate the arms.

    right toe brake  -> forward     left toe brake -> backward     both -> stand still
    rudder, left foot forward -> turn right    right foot forward -> turn left
    (the user's choice on tahiti-d1-004, 2026-11-28: the hand-off's drive.py has it the other
    way, aircraft style; turn="left-foot-left" restores that)
    (a toe brake pressed: the rudder is ignored, so turns are in place)

The mapping, caps, ramp and the pedals' start check are the pedal hand-off's own code
(tfrp-pedal-drive: drive.stream), used as is. This module only decides WHEN the robot may
walk and sends merai's sticky set_velocity.

Safety:
  - The robot walks only while the program says so (allow(True) each loop tick: the arms
    follow you, the video is live, the robot is in WALK_TELEOP). Anything else stops it.
  - After any stop the pedals must come back to rest (brakes up, rudder centred) before it walks again,
    so a foot left on a pedal does not start it walking when the arms re-engage.
  - set_velocity is sticky (the SDK republishes it at 50 Hz by itself), so if the main loop
    stops calling allow() for HEARTBEAT_S this thread stops the robot.
  - Pedals unplugged, or this thread failing: stop.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

DEFAULT_PEDAL_DIR = Path.home() / "Downloads" / "tfrp-pedal-drive-2026-11-23" / "tfrp-pedal-drive"
HEARTBEAT_S = 0.3   # the main loop silent this long while walking: stop
REST = 1e-3         # |vx|, |yaw| below this counts as no command


def load_drive(pedal_dir: str | os.PathLike | None = None):
    """Import the pedal hand-off's drive.py (it imports its own pedals.py next to it)."""
    path = Path(pedal_dir or os.environ.get("TFRP_PEDALS", DEFAULT_PEDAL_DIR)).expanduser().resolve()
    if not (path / "drive.py").is_file():
        raise RuntimeError(f"tfrp-pedal-drive not found at {path}: pass --pedals-dir or set TFRP_PEDALS")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import drive  # noqa: E402  (the hand-off's module)
    return drive


class PedalWalk:
    def __init__(self, robot, *, max_vx: float, max_yaw: float, ramp_s: float,
                 pedal_dir=None, log=print, drive=None, turn: str = "left-foot-right") -> None:
        self.robot = robot
        self.log = log
        if turn not in ("left-foot-right", "left-foot-left"):
            raise ValueError(f"turn must be left-foot-right or left-foot-left, not {turn!r}")
        # drive.py: left foot forward = yaw + (turn left). Flipped here, after its mapping and ramps.
        self.yaw_sign = -1.0 if turn == "left-foot-right" else 1.0
        self.raw = (None, None, None)   # the pedals' last raw numbers: right brake, left brake, rudder
        self.limits = {"max_vx": float(max_vx), "max_yaw": float(max_yaw), "ramp_s": float(ramp_s)}
        drive = drive or load_drive(pedal_dir)
        self._stream = drive.stream
        # The pedals themselves at rest (brakes up, rudder in its dead zone): the hand-off's start check.
        self._rest_problem = drive.start_problem
        self._lock = threading.Lock()
        self._allowed = False
        self._why = "not started"
        self._beat = 0.0
        self._halt = threading.Event()
        self._thread = None
        self.pedal_status = "no pedal data yet"
        self.sent = (0.0, 0.0)          # what the robot was last told: (vx, yaw)
        self.need_rest = True           # pedals must be at rest before walking (again)

    # --- main loop side -----------------------------------------------------
    def allow(self, allowed: bool, why: str = "") -> None:
        """Call every loop tick: may the robot walk now (and if not, why)?"""
        with self._lock:
            self._allowed = bool(allowed)
            self._why = why
            self._beat = time.monotonic()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="pedal-walk", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._send(0.0, 0.0, force=True)

    def report(self) -> str:
        return self._report() + "  pedals " + " ".join("--" if v is None else str(v) for v in self.raw)

    def _report(self) -> str:
        vx, yaw = self.sent
        if vx or yaw:
            return f"walk vx {vx:+.2f} m/s yaw {yaw:+.2f} rad/s"
        with self._lock:
            why = self._why if not self._allowed else ""
        if self.pedal_status != "DRIVING":
            return "walk off (" + self.pedal_status + ")"
        if why:
            return f"walk off ({why})"
        if self.need_rest:
            return "walk off (release the pedals)"
        return "walk ready"

    # --- pedal thread -------------------------------------------------------
    def _send(self, vx: float, yaw: float, force: bool = False) -> None:
        if not force and (vx, yaw) == self.sent:
            return
        try:
            if vx == 0.0 and yaw == 0.0:
                self.robot.stop()
            else:
                self.robot.set_velocity(vx, 0.0, yaw)
            self.sent = (vx, yaw)
        except Exception as e:  # never leave the robot walking on a failed call: try stop
            self.log(f"walk: could not send velocity ({e}): stopping")
            try:
                self.robot.stop()
            finally:
                self.sent = (0.0, 0.0)

    def _run(self) -> None:
        last_status = None
        try:
            for c in self._stream(self.limits):
                if self._halt.is_set():
                    break
                self.raw = (c.x, c.y, c.z)
                self.pedal_status = c.status if not c.status.startswith("DRIVING") else "DRIVING"
                if c.status != last_status and not c.status.startswith("DRIVING"):
                    self.log(f"pedals: {c.status}")
                last_status = c.status
                with self._lock:
                    allowed, why, beat = self._allowed, self._why, self._beat
                fresh = time.monotonic() - beat < HEARTBEAT_S
                at_rest = c.x is not None and self._rest_problem(c.x, c.y, c.z if c.z is not None else 512) is None
                ok = allowed and fresh and c.status == "DRIVING"
                if not ok:
                    if self.sent != (0.0, 0.0):
                        reason = why if not allowed else ("teleop loop stalled" if not fresh else c.status)
                        self.log(f"walk: stopped ({reason})")
                    self.need_rest = True
                    self._send(0.0, 0.0)
                    continue
                if self.need_rest:
                    if not at_rest:
                        self._send(0.0, 0.0)
                        continue
                    self.need_rest = False
                self._send(0.0 if abs(c.vx) < REST else c.vx, 0.0 if abs(c.yaw) < REST else self.yaw_sign * c.yaw)
        except Exception as e:
            self.log(f"walk: pedal thread failed ({e!r}): robot stopped, walking off")
            self.pedal_status = f"failed: {e.__class__.__name__}"
        finally:
            self._send(0.0, 0.0, force=True)
