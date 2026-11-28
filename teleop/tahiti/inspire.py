"""Inspire hands on the real robot.

Two ways to reach them:
  merai    merai_manip.Hands, the robot's own hand service (merai_hand, scripts/hands.sh).
  inspire  the Inspire SDK (inspire_hand_ws) over its DDS topics rt/inspire_hand/*,
           through inspire_bridge.py in .venv-inspire. Needs the Inspire driver running,
           or --hand-driver to run it here (Modbus TCP to the hands).
Never run both against the same hands.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from .fingers import inspire_angles

SEND_HZ = 30.0
MIN_CHANGE = 5            # hand units (0..1000); smaller changes wait for the refresh
REFRESH_S = 0.5
STATE_WAIT_S = 3.0
REPO_ROOT = Path(__file__).resolve().parents[2]
INSPIRE_PYTHON = Path(os.environ.get("INSPIRE_PYTHON", REPO_ROOT / ".venv-inspire" / "bin" / "python"))
BRIDGE = Path(__file__).with_name("inspire_bridge.py")


class _MeraiHands:
    def __init__(self, interface, domain_id) -> None:
        from merai_manip import Hands  # the simulator never imports this module

        self.hands = Hands(interface, domain_id=domain_id, wait=STATE_WAIT_S)

    def connected(self, side: str) -> bool:
        return self.hands.connected(side)

    def send(self, side, angles, speed, force) -> None:
        self.hands.set_angles(side, angles, speed=speed, force=force)

    def close(self) -> None:
        self.hands.close()


class _InspireBridge:
    def __init__(self, interface, domain_id, driver: bool, left_ip: str, right_ip: str, log) -> None:
        if not INSPIRE_PYTHON.exists():
            raise TimeoutError(f"{INSPIRE_PYTHON} not found: set up .venv-inspire (TAHITI_D1.md)")
        cmd = [str(INSPIRE_PYTHON), str(BRIDGE), "--domain", str(domain_id)]
        if interface:
            cmd += ["--interface", interface]
        if driver:
            cmd += ["--driver", "--left-ip", left_ip, "--right-ip", right_ip]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.setdefault("QT_QPA_PLATFORM", "offscreen")   # the SDK imports Qt
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     bufsize=1, env=env, start_new_session=True)
        self.status: dict[str, float | None] = {"left": None, "right": None}
        self.log = log
        threading.Thread(target=self._read, daemon=True).start()
        deadline = time.monotonic() + STATE_WAIT_S + (4.0 if driver else 2.0)
        while time.monotonic() < deadline and not all(self.connected(s) for s in self.status):
            if self.proc.poll() is not None:
                raise TimeoutError(f"the Inspire bridge exited (code {self.proc.returncode})")
            time.sleep(0.1)
        if not any(self.connected(s) for s in self.status):
            self.close()
            raise TimeoutError("no state on rt/inspire_hand/state/l or /r. Is the Inspire driver "
                               "running (or pass --hand-driver)? Right DDS domain / interface?")

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue    # DDS chatter
            if "status" in msg:
                self.status = msg["status"]

    def connected(self, side: str) -> bool:
        age = self.status.get(side)
        return age is not None and age < 1.5

    def send(self, side, angles, speed, force) -> None:
        if self.proc.poll() is not None:
            return
        try:
            self.proc.stdin.write(json.dumps({side: angles, "speed": speed, "force": force}) + "\n")
        except (BrokenPipeError, OSError):
            pass

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class InspireOutput:
    """Sends finger closure to both hands, rate-limited. Hands keep their last target on exit."""

    def __init__(self, sides, *, backend: str, interface: str | None, domain_id: int | None,
                 speed: int, force: int, log, inspire_domain: int = 0, driver: bool = False,
                 left_ip: str = "192.168.123.210", right_ip: str = "192.168.123.211") -> None:
        self.sides = tuple(sides)
        self.speed, self.force = int(speed), int(force)
        self.log = log
        if backend == "merai":
            self.hands = _MeraiHands(interface, domain_id)
        else:
            self.hands = _InspireBridge(interface, inspire_domain, driver, left_ip, right_ip, log)
        self._sent: dict[str, list[int]] = {}
        self._sent_t: dict[str, float] = {}
        self._next_t = 0.0
        self._limits_set = False
        missing = [side for side in self.sides if not self.hands.connected(side)]
        if missing:
            log(f"Inspire hands ({backend}): {', '.join(missing)} not connected")
        else:
            log(f"Inspire hands ({backend}): connected")

    def update(self, closed: dict[str, dict[str, float]], now: float) -> None:
        if now < self._next_t:
            return
        self._next_t = now + 1.0 / SEND_HZ
        for side in self.sides:
            target = inspire_angles(closed[side])
            last = self._sent.get(side)
            if (last is not None and max(abs(a - b) for a, b in zip(target, last)) < MIN_CHANGE
                    and now - self._sent_t.get(side, 0.0) < REFRESH_S):
                continue
            first = not self._limits_set
            self.hands.send(side, target, self.speed if first else None, self.force if first else None)
            self._sent[side], self._sent_t[side] = target, now
        self._limits_set = True

    def close(self) -> None:
        self.hands.close()
