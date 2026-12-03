"""Vision Pro side of the Tahiti teleop: hand poses in, robot camera out.

AVPSource turns TeleVuer's raw OpenXR poses into the XRFrame the merai teleop
controller consumes. Vision Pro hand tracking has no buttons, so keyboard
presses are delivered as the controller's A + X (start/stop) and B + Y (freeze).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from merai_teleop.filters import OneEuroQuat, OneEuroVec
from merai_teleop.frames import mat_to_quat
from merai_teleop.input import Pose, Source, XRFrame

from .calibration import OperatorPose, measure
from .fingers import valid_joints
from .robot import HAND_STALE_S


def cert_paths() -> tuple[Path, Path]:
    cert, key = os.getenv("XR_TELEOP_CERT"), os.getenv("XR_TELEOP_KEY")
    if cert and key:
        return Path(cert), Path(key)
    conf = Path.home() / ".config" / "xr_teleoperate"
    return conf / "cert.pem", conf / "key.pem"


def headset_url(ip: str, port: int = 8012) -> str:
    """The page to open on the headset. Vuer's page stops reconnecting after 3
    tries (about 9 s) unless these options tell it to keep trying."""
    return f"https://{ip}:{port}/?ws=wss://{ip}:{port}&reconnect=100000&interval=1000"


# Added to every position. The controller treats a pose within 1 cm of the origin
# as untracked, but a headset can legitimately start there. Only differences
# between poses are used, so a shared offset changes nothing else.
ORIGIN_SHIFT = np.array([0.0, 5.0, 0.0])

# Vuer does not stream the head pose during VR: TeleVuer keeps the browser's
# pre-VR camera, about 32 deg off. "Forward" is therefore the VR session's -Z,
# the way the operator faced on entering VR. The hands are used only to refuse
# a start when the operator has clearly turned away from it.
SESSION_FORWARD_HEAD = Pose(ORIGIN_SHIFT + np.array([0.0, 1.6, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
FACING_TOLERANCE_DEG = 45.0
MIN_HAND_SPACING_M = 0.10

# Thumb-to-index distance. Vuer's own pinch flag needs under 1 cm between joint
# centres, which a real pinch often does not reach.
PINCH_ON_M = 0.025
PINCH_OFF_M = 0.04
PINCH_HOLD_S = 1.0
IN_VR_TIMEOUT_S = 1.0
# One-Euro smoothing of head and wrist poses. The SDK's Pico values (1.0 Hz, beta 0.05)
# barely adapt for speeds in m/s and rad/s: in a simulated fast reach (0.3 m in 0.5 s,
# 1.5 mm noise at 60 Hz) they lagged 117 ms with 10 cm worst error. 1.5 / 5.0: 17 ms and
# 2.2 cm, still under 0.5 mm (0.15 deg) jitter at rest. (2026-11-26)
HAND_FILTER_MINCUTOFF = 1.5
HAND_FILTER_BETA = 5.0


def _is_rigid(T: np.ndarray) -> bool:
    R = T[:3, :3]
    return bool(np.all(np.isfinite(T))
                and abs(np.linalg.det(R) - 1.0) <= 0.05
                and np.linalg.norm(R.T @ R - np.eye(3)) <= 0.05
                and not np.array_equal(T, np.eye(4)))  # a placeholder, not a measurement


def _pose_from_matrix(T: np.ndarray) -> Pose:
    """A Pose, or the identity (which reads as not tracked) if T is not a real pose."""
    if not _is_rigid(T):
        return Pose.identity()
    return Pose(T[:3, 3] + ORIGIN_SHIFT, mat_to_quat(T[:3, :3]))


class AVPSource(Source):
    def __init__(self, tv, arms: tuple[str, ...], *, glitch_pos: float, glitch_rot: float,
                 mapping: str = "relative", mincutoff: float = HAND_FILTER_MINCUTOFF,
                 beta: float = HAND_FILTER_BETA,
                 finger_teleop: bool = False) -> None:
        self.tv = tv
        # With the fingers teleoperated a thumb-index pinch is a grasp, so the
        # stop gesture becomes thumb on the little fingertip (index away).
        self.finger_teleop = finger_teleop
        self.arms = tuple(arms)
        self.mapping = mapping
        self.pinch_progress = 0.0
        self._pinch_start: float | None = None
        self._pinch_armed = True
        self.glitch_pos = glitch_pos
        self.glitch_rot = glitch_rot
        self._pos = {k: OneEuroVec(mincutoff, beta) for k in ("head", "left", "right")}
        self._rot = {k: OneEuroQuat(mincutoff, beta) for k in ("head", "left", "right")}
        self._raw: dict[str, Pose] = {}
        self._poses = {k: Pose.identity() for k in ("head", "left", "right")}
        self._last_hands: tuple[int, ...] | None = None
        self._sample_counts: dict[str, int] = {}
        self._fresh_t = 0.0
        self._seq = 0
        self._toggle = threading.Event()
        self._freeze = threading.Event()
        self._latest: dict[str, np.ndarray] = {}
        self._changed_t = {k: -np.inf for k in ("head", "left", "right")}
        self._has_hands = False
        self._hand_events = 0
        self._hand_event_t = -np.inf
        self._operator_head: Pose | None = None

    @property
    def has_data(self) -> bool:
        return self._has_hands

    def health(self, now: float) -> dict[str, str]:
        """For head and each hand: live, stale, invalid or no data."""
        status = {}
        for key in ("head", "left", "right"):
            T = self._latest.get(key)
            if T is None or not np.any(T):
                status[key] = "no data"
            elif not _is_rigid(T):
                status[key] = "invalid"
            elif now - self._changed_t[key] > HAND_STALE_S:
                status[key] = "stale"
            else:
                status[key] = "live"
        return status

    def start_blocker(self, now: float) -> str | None:
        """Why teleop cannot start right now, or None if it can."""
        if not self.connected():
            return "the Vision Pro is not connected. Reload the page on the headset and enter VR."
        if self.tv.xr_sockets.value == 0:
            return ("an old copy of the page is open. Close that Safari tab and open the address again.")
        if not self.in_vr(now):
            return "the page is open but no VR frames are arriving. Tap Enter VR on the headset."
        status = self.health(now)
        missing = [side for side in self.arms if status[side] != "live"]
        if missing:
            return (f"in VR, but the headset is not reporting your {' and '.join(missing)} hand. "
                    "Hold it up in front of you. If this continues, allow hand tracking for this site.")
        if self.mapping == "direct":
            if status["head"] != "live":
                return f"--map direct needs a live head pose (head is {status['head']})."
            if status["left"] != "live" or status["right"] != "live":
                return "keep both hands in view."
            return None
        if status["left"] == status["right"] == "live":
            across = self._poses["right"].pos - self._poses["left"].pos
            if np.hypot(across[0], across[2]) < MIN_HAND_SPACING_M:
                return "hold your hands at least 10 cm apart, in front of you."
            if abs(np.degrees(np.arctan2(across[2], across[0]))) > FACING_TOLERANCE_DEG:
                return "face the way you faced when you entered VR, with both hands in front of you."
        return None

    def operator_pose(self) -> tuple[OperatorPose | None, str | None]:
        """Your calibration pose right now, or what is wrong with it."""
        return measure(self._latest["head"], self._latest["left"], self._latest["right"])

    def hold_operator(self, pose: OperatorPose) -> None:
        """Freeze your body position, so nodding or looking around cannot move the robot."""
        self._operator_head = Pose(pose.head + ORIGIN_SHIFT, mat_to_quat(pose.yaw_rotation))

    def connected(self) -> bool:
        return self.tv.open_sockets.value > 0

    def in_vr(self, now: float) -> bool:
        """The page streams hand events only during an immersive session."""
        return now - self._hand_event_t < IN_VR_TIMEOUT_S

    def pinch_fired(self, now: float) -> bool:
        """True once each time both hands hold a thumb-index pinch for PINCH_HOLD_S.
        Both hands: a one-hand pinch is a grasp when the fingers are teleoperated."""
        status = self.health(now)
        limit = PINCH_OFF_M if self._pinch_start is not None else PINCH_ON_M
        # Thumb tip to index tip, measured on the headset page each frame.
        values = (self.tv.left_hand_pinchValue, self.tv.right_hand_pinchValue)
        # A value of exactly 0 is TeleVuer's default when no pinch data arrived.
        if not (status["left"] == status["right"] == "live" and all(0.0 < v < limit for v in values)):
            self._pinch_start = None
            self._pinch_armed = True
            self.pinch_progress = 0.0
            return False
        if self._pinch_start is None:
            self._pinch_start = now
        self.pinch_progress = min((now - self._pinch_start) / PINCH_HOLD_S, 1.0)
        if self.pinch_progress >= 1.0 and self._pinch_armed:
            self._pinch_armed = False
            return True
        return False

    @property
    def gesture(self) -> str:
        """The start/stop gesture, for on-screen hints."""
        return "Pinch thumb and index, both hands, 1 s"

    def finger_joints(self, side: str, now: float) -> np.ndarray | None:
        """The 25 WebXR hand joint positions while that hand is live, else None."""
        if self.health(now).get(side) != "live":
            return None
        points = np.array(self.tv.left_hand_positions if side == "left" else self.tv.right_hand_positions)
        return points if valid_joints(points) else None

    def press_toggle(self) -> None:
        self._toggle.set()

    def press_freeze(self) -> None:
        self._freeze.set()

    def _filtered(self, key: str, T: np.ndarray, now: float) -> Pose:
        pose = _pose_from_matrix(T)
        previous = self._raw.get(key)
        self._raw[key] = pose
        jumped = previous is not None and previous.valid() and pose.valid() and (
            np.linalg.norm(pose.pos - previous.pos) > self.glitch_pos
            or 2.0 * np.arccos(np.clip(abs(np.dot(pose.quat, previous.quat)), 0.0, 1.0)) > self.glitch_rot)
        if not pose.valid() or jumped:
            # Filtering a jump would turn it into a fast ramp that looks like real
            # motion. Passing it through intact lets the controller reject it.
            self._pos[key].reset()
            self._rot[key].reset()
        if not pose.valid():
            return pose
        return Pose(self._pos[key](pose.pos, now), self._rot[key](pose.quat, now))

    def read(self, now: float) -> XRFrame | None:
        toggle, freeze = self._toggle.is_set(), self._freeze.is_set()
        self._toggle.clear()
        self._freeze.clear()

        events = self.tv.hand_events.value
        if events != self._hand_events:
            self._hand_events = events
            self._hand_event_t = now
        matrices = {"head": self.tv.head_pose, "left": self.tv.left_arm_pose,
                    "right": self.tv.right_arm_pose}
        for key, T in matrices.items():
            count = self.tv.samples[key].value
            if count != self._sample_counts.get(key, 0):
                self._sample_counts[key] = count
                self._changed_t[key] = now
            self._latest[key] = T
        # TeleVuer's ready flag can stay false while valid poses are arriving.
        self._has_hands = self._has_hands or any(_is_rigid(matrices[s]) for s in self.arms)
        if not self.has_data:
            return None

        hand_counts = tuple(self._sample_counts.get(side, 0) for side in self.arms)
        if hand_counts != self._last_hands:
            self._last_hands = hand_counts
            poses = {key: self._filtered(key, T, now) for key, T in matrices.items()}
            self._poses = poses
            # Only a live, valid sample of every driven hand counts as fresh, so
            # a lost hand makes the controller hold and then send the arms home.
            if all(poses[side].valid() and now - self._changed_t[side] <= HAND_STALE_S
                   for side in self.arms):
                self._fresh_t = now
                self._seq += 1

        if self.mapping == "direct":
            head = self._operator_head or self._poses["head"]
        else:
            head = SESSION_FORWARD_HEAD
        return XRFrame(t=now, fresh_t=self._fresh_t, seq=self._seq,
                       head=head, lhand=self._poses["left"],
                       rhand=self._poses["right"],
                       a=toggle, x=toggle, b=freeze, y=freeze)


# The D436 colour stream on tahiti-d1-004, for when the camera server gives no intrinsics:
# s/n 408122072338, on the Jetson since 2026-12-02 (merai_sdk2 jetson/config/teleimager_server.yaml).
DEFAULT_CAMERA = {"width": 640, "height": 480, "fx": 387.82, "fy": 387.35, "ppx": 318.89, "ppy": 239.39}


def camera_info() -> dict:
    """The robot's colour stream: width, height and pinhole intrinsics (pixels)."""
    from merai_manip import Camera  # imported here so the simulator never loads the robot client

    with Camera(color=True, depth=False) as cam:
        i = cam.intrinsics
        # The camera server's own H.264 WebRTC stream, if it runs one (teleimager does, on HTTPS).
        webrtc = ({"host": cam.host, "webrtc_port": int(cam.info["webrtc_port"])}
                  if cam.info.get("enable_webrtc") and cam.info.get("webrtc_port") else {})
        if i is not None:
            return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy} | webrtc
        # The camera server did not answer its config port: is it streaming at all?
        try:
            height, width = cam.color(timeout=3.0).shape[:2]
        except TimeoutError:
            raise TimeoutError(f"no camera server at {cam.host}:{cam.port} (switched off?)") from None
        scale = width / DEFAULT_CAMERA["width"]
        return {k: (v * scale if k not in ("width", "height") else v) for k, v in DEFAULT_CAMERA.items()} | \
            {"width": width, "height": height} | webrtc


class HeadsetVideo:
    """The head camera on the headset, by one of two paths, and how old the picture is.

    webrtc: the headset takes the camera server's H.264 stream straight from the robot
            (about 3 Mbit/s, one Wi-Fi hop). The laptop pulls no frames; the page reports
            how fresh its picture is. If the page cannot get it (for example the robot's
            certificate is not accepted yet) it asks for the jpeg path instead.
    jpeg:   the laptop pulls the camera's JPEGs and forwards them (about 14 + 5 Mbit/s at
            15 fps: enough on 2026-11-27 to stall the robot's joint data over Wi-Fi).
    """

    WEBRTC_FIRST_FRAME_S = 10.0   # before the page has reported anything, the video counts as this old at most

    def __init__(self, tv, image_shape: tuple[int, int], mode: str, log=print) -> None:
        self.tv, self.image_shape, self.mode, self.log = tv, image_shape, mode, log
        self.jpeg: CameraFeed | None = CameraFeed(tv, image_shape) if mode == "jpeg" else None
        self._t0 = time.monotonic()

    def start(self) -> None:
        self._t0 = time.monotonic()
        if self.jpeg is not None:
            self.jpeg.start()

    def poll(self) -> None:
        """Switch to the jpeg path once the page says WebRTC does not work."""
        if self.jpeg is None and self.tv.jpeg_requested():
            self.log("headset could not get the WebRTC video: falling back to JPEG through the laptop")
            self.mode = "jpeg"
            self.jpeg = CameraFeed(self.tv, self.image_shape)
            self.jpeg.start()

    def age(self) -> float:
        """Seconds since the last live frame reached the headset."""
        if self.jpeg is not None:
            return self.jpeg.age()
        reported = self.tv.video_report()
        if reported is None:
            return time.monotonic() - self._t0
        age, at = reported
        return age + (time.monotonic() - at)

    def stop(self) -> None:
        if self.jpeg is not None:
            self.jpeg.stop()


def switch_camera_on(interface: str | None, domain_id: int | None) -> None:
    """Start the robot's camera server (merai_teleimager) if it is off. Never moves the robot."""
    from merai_manip import Services

    with Services(interface, domain_id=domain_id) as services:
        if not services.status()["camera"]:
            services.camera(True)


class CameraFeed(threading.Thread):
    """Streams the head camera to the headset and tracks how old the video is."""

    MAX_FRAME_AGE_S = 0.5
    SNAPSHOT_EVERY_S = 0.5
    snapshot_dir: Path | None = None   # set to save a frame every SNAPSHOT_EVERY_S (diagnostics)
    _next_snapshot = 0.0

    def __init__(self, tv, image_shape: tuple[int, int], fps: float = 30.0) -> None:
        from merai_manip import Camera

        super().__init__(name="tahiti_camera_feed", daemon=True)
        self.tv = tv
        self.height, self.width = image_shape
        self.period = 1.0 / fps
        self.camera = Camera(color=True, depth=False, color_fps=fps)
        self._halt = threading.Event()
        self._last_frame_t = time.monotonic()

    def age(self) -> float:
        """Seconds since the last live frame reached the headset."""
        return time.monotonic() - self._last_frame_t

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                frame = self.camera.read(timeout=0.5)
            except (TimeoutError, RuntimeError):
                continue
            if frame.color is not None and frame.age_s < self.MAX_FRAME_AGE_S:
                bgr = frame.color[:, :, ::-1]
                if bgr.shape[:2] != (self.height, self.width):
                    bgr = cv2.resize(bgr, (self.width, self.height))
                self.tv.render_to_xr(bgr)
                self._last_frame_t = time.monotonic() - frame.age_s
                if self.snapshot_dir is not None and time.monotonic() >= self._next_snapshot:
                    # Named by time.monotonic(), the clock of the --record-wrists rows.
                    self._next_snapshot = time.monotonic() + self.SNAPSHOT_EVERY_S
                    cv2.imwrite(str(self.snapshot_dir / f"{self._last_frame_t:.2f}.jpg"), bgr)
            self._halt.wait(self.period)

    def start(self) -> None:
        self.camera.start()
        self._last_frame_t = time.monotonic()
        super().start()

    def stop(self) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(timeout=1.0)
        self.camera.stop()
