"""Browser simulation of the Tahiti D1 teleop, with no robot connection.

The same IK, limits, collision avoidance and teleop state machine as the real
program run here against a simulated robot, shown in a viser web page. Hand
targets come from gizmos dragged in the browser, or from a real Vision Pro.

This module must never load the `merai` robot client: run() refuses to start if
it is present, so a simulation cannot command the robot.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import viser
from merai_teleop.controller import State
from merai_teleop.frames import M_PICO_TO_ROBOT, mat_to_quat, orthonormalize, slerp_limit
from merai_teleop.input import Pose, Source, XRFrame
from merai_teleop.model import SIDES
from merai_teleop.output import SimUpperBodySink

from .avp import AVPSource, cert_paths
from .calibration import apply_to_controller, estimate
from .fingers import FingerRetarget, urdf_angles
from .robot import (HAND_SITE, REPO_ROOT, URDF_PATH, build_controller, build_tahiti, is_finger_joint,
                    write_kinematic_urdf)

MESH_CACHE = Path.home() / ".cache" / "tahiti_d1_sim"
MAX_FACES_PER_LINK = 8000
VIEWER_HZ = 30.0

# Lighter meshes for the headset, which draws the robot in 3D.
MAX_FACES_PER_LINK_VR = 2500


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tahiti D1 teleop simulation in the browser (no robot)")
    parser.add_argument("--input", choices=["browser", "avp"], default="browser",
                        help="browser (default): drag the hand gizmos. avp: use a real Vision Pro")
    parser.add_argument("--arms", choices=["both", "right", "left"], default="both")
    parser.add_argument("--wrist-max-vel", type=float, default=None, metavar="RAD_S",
                        help="cap the wrist joints only at this speed (e.g. 0.8): smoother, a few deg less "
                             "accurate. Default: the arms' speed")
    parser.add_argument("--vel-scale", type=float, default=0.5,
                        help="fraction of the IK joint speed limits, in (0, 1] (default 0.5)")
    parser.add_argument("--map", choices=["relative", "direct"], default=None,
                        help="Vision Pro: direct (default) glides the robot's hands to match yours on "
                             "start. relative keeps the starting offset. Browser input is always relative")
    parser.add_argument("--waist", action="store_true", help="let the IK use waist yaw")
    parser.add_argument("--hold-left-wrist", action="store_true",
                        help="hold the left wrist (roll, pitch, yaw) at home; the left arm follows hand position only")
    # Old flags: the left wrist is driven by default now.
    parser.add_argument("--left-wrist", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--left-wrist-roll", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--manual-start", action="store_true",
                        help="Vision Pro: wait for a two-hand pinch instead of starting as soon as "
                             "both hands are tracked")
    parser.add_argument("--no-fingers", action="store_true",
                        help="Vision Pro: leave the Inspire hands open instead of following your fingers")
    parser.add_argument("--gemini", action="store_true",
                        help="Gemini Live hears this laptop's mic and suggests replies, as subtitles in the "
                             "headset. Needs GEMINI_API_KEY")
    parser.add_argument("--voice-mode", choices=["operator", "gemini"], default=None,
                        help="operator: your mic converted (--voice-convert, default omega) on your headphones, "
                             "Gemini suggests replies as subtitles. gemini: Gemini answers aloud on your "
                             "headphones. This laptop's mic stands in for the robot's (use headphones)")
    parser.add_argument("--voice-convert", default=None, metavar="VOICE",
                        help="your mic, converted live to VOICE (voice_clone preset or WAV), on this laptop's "
                             "headphones: what the robot would say. Needs voice_clone and a CUDA GPU")
    parser.add_argument("--host", default="127.0.0.1",
                        help="web UI address (default: this laptop only)")
    parser.add_argument("--port", type=int, default=8080, help="web UI port")
    args = parser.parse_args(argv)
    args.gemini_speak = args.voice_mode == "gemini"
    if args.voice_mode:
        args.gemini = True
        if args.voice_mode == "operator":
            args.voice_convert = args.voice_convert or "omega"
        elif args.voice_convert:
            parser.error("--voice-mode gemini: Gemini has the speaker; drop --voice-convert")
    if not 0.0 < args.vel_scale <= 1.0:
        parser.error("--vel-scale must be in (0, 1]")
    if args.input == "browser" and args.map == "direct":
        parser.error("--map direct needs --input avp")
    if args.map is None:
        args.map = "direct" if args.input == "avp" else "relative"
    return args


def load_visuals(max_faces: int = MAX_FACES_PER_LINK) -> dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int, int]]]:
    """Link name -> (vertices, faces, rgb), decimated for the browser and cached."""
    MESH_CACHE.mkdir(parents=True, exist_ok=True)
    visuals = {}
    for link in ET.parse(URDF_PATH).getroot().findall("link"):
        mesh = link.find("visual/geometry/mesh")
        if mesh is None:
            continue
        path = URDF_PATH.parent / mesh.get("filename")
        stat = path.stat()
        cache = MESH_CACHE / f"{path.stem}-{stat.st_size}-{int(stat.st_mtime)}-{max_faces}.npz"
        if cache.exists():
            data = np.load(cache)
            vertices, faces = data["vertices"], data["faces"]
        else:
            loaded = trimesh.load(path, force="mesh")
            if len(loaded.faces) > max_faces:
                loaded = loaded.simplify_quadric_decimation(face_count=max_faces)
            vertices = np.asarray(loaded.vertices, dtype=np.float32)
            faces = np.asarray(loaded.faces, dtype=np.uint32)
            np.savez(cache, vertices=vertices, faces=faces)
        color = link.find("visual/material/color")
        rgba = [float(v) for v in color.get("rgba").split()] if color is not None else [0.85, 0.85, 0.85, 1]
        visuals[link.get("name")] = (vertices, faces, tuple(int(c * 255) for c in rgba[:3]))
    return visuals


class Kinematics:
    """Whole-body forward kinematics from the URDF, with the pelvis at the origin."""

    def __init__(self, joint_names) -> None:
        with tempfile.TemporaryDirectory(prefix="tahiti_sim_") as tmp:
            urdf = Path(tmp) / "kinematics.urdf"
            write_kinematic_urdf(urdf, fingers=True)
            self.model = mujoco.MjModel.from_xml_path(str(urdf))
        self.data = mujoco.MjData(self.model)
        self.adr = np.array([self.model.joint(n).qposadr[0] for n in joint_names])
        self.finger_adr = {self.model.joint(i).name: self.model.joint(i).qposadr[0]
                           for i in range(self.model.njnt) if is_finger_joint(self.model.joint(i).name)}
        self.links = [self.model.body(i).name for i in range(1, self.model.nbody)]
        self.link_ids = {name: i + 1 for i, name in enumerate(self.links)}

    def set_fingers(self, angles: dict[str, float]) -> None:
        """URDF finger joint -> angle; applied on the next update()."""
        for name, value in angles.items():
            if name in self.finger_adr:
                self.data.qpos[self.finger_adr[name]] = value

    def update(self, q: np.ndarray) -> None:
        self.data.qpos[self.adr] = q
        mujoco.mj_kinematics(self.model, self.data)

    def link_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        i = self.link_ids[name]
        return self.data.xpos[i].copy(), self.data.xmat[i].reshape(3, 3).copy()

    def hand(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.link_pose(f"{side}_wrist_yaw_link")
        return p + R @ np.asarray(HAND_SITE[side]), R

    def poses(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.xpos[1:].copy(), self.data.xquat[1:].copy()


class BrowserSource(Source):
    """Hand targets from browser gizmos, delivered in the form a headset sends them."""

    MAX_SPEED = 1.0       # m/s, so a fast drag is not mistaken for a tracking glitch
    MAX_ANG_SPEED = 2.0   # rad/s

    def __init__(self, arms: tuple[str, ...], dt: float) -> None:
        self.arms = tuple(arms)
        self.dt = dt
        self.tracking = True
        self.accepting = False
        self.has_data = True
        self._lock = threading.Lock()
        self._current: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._goal: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._fresh_t = 0.0
        self._seq = 0
        self._toggle = threading.Event()
        self._freeze = threading.Event()

    def press_toggle(self) -> None:
        self._toggle.set()

    def press_freeze(self) -> None:
        self._freeze.set()

    def start_blocker(self, now: float) -> str | None:
        return None if self.tracking else "tracking loss is being simulated."

    def align(self, side: str, p: np.ndarray, R: np.ndarray) -> None:
        with self._lock:
            self._current[side] = (p.copy(), R.copy())
            self._goal[side] = (p.copy(), R.copy())

    def set_goal(self, side: str, p: np.ndarray, R: np.ndarray) -> None:
        with self._lock:
            if self.accepting:
                self._goal[side] = (p.copy(), R.copy())

    def goal(self, side: str) -> tuple[np.ndarray, np.ndarray] | None:
        with self._lock:
            return self._goal.get(side)

    @staticmethod
    def _to_xr(p: np.ndarray, R: np.ndarray) -> Pose:
        M = M_PICO_TO_ROBOT
        return Pose(M.T @ p, mat_to_quat(M.T @ R @ M))

    def read(self, now: float) -> XRFrame:
        toggle, freeze = self._toggle.is_set(), self._freeze.is_set()
        self._toggle.clear()
        self._freeze.clear()
        poses = {side: Pose.identity() for side in SIDES}
        with self._lock:
            for side in self.arms:
                if side not in self._current:
                    continue
                p, R = self._current[side]
                goal_p, goal_R = self._goal[side]
                step = goal_p - p
                distance = np.linalg.norm(step)
                if distance > self.MAX_SPEED * self.dt:
                    step *= self.MAX_SPEED * self.dt / distance
                p = p + step
                R = orthonormalize(slerp_limit(R, goal_R, self.MAX_ANG_SPEED * self.dt))
                self._current[side] = (p, R)
                poses[side] = self._to_xr(p, R)
            if self.tracking:
                self._fresh_t = now
                self._seq += 1
        head = Pose(M_PICO_TO_ROBOT.T @ np.array([0.0, 0.0, 0.6]), np.array([1.0, 0.0, 0.0, 0.0]))
        return XRFrame(t=now, fresh_t=self._fresh_t, seq=self._seq, head=head,
                       lhand=poses["left"], rhand=poses["right"],
                       a=toggle, x=toggle, b=freeze, y=freeze)


def _rotation_to_wxyz(R: np.ndarray) -> np.ndarray:
    return mat_to_quat(R)


def _wxyz_to_rotation(wxyz) -> np.ndarray:
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(wxyz, dtype=float))
    return matrix.reshape(3, 3)


class Viewer:
    """The web UI: the robot, draggable hand targets, controls and live readouts."""

    def __init__(self, cfg, ik_model, kinematics: Kinematics, visuals, source, arms,
                 left_wrist: bool, input_mode: str, host: str, port: int) -> None:
        self.cfg = cfg
        self.ik_model = ik_model
        self.source = source
        self.arms = tuple(arms)
        self.input_mode = input_mode
        self.quit_requested = threading.Event()
        self.message = ""
        self.before_start = None
        self.user_stopped = False   # stopped on purpose: no automatic restart
        self._latest: dict | None = None
        self._halt = threading.Event()

        self.server = viser.ViserServer(host=host, port=port, label="Tahiti D1 simulation", verbose=False)
        scene = self.server.scene
        scene.set_up_direction("+z")
        scene.add_grid("/grid", width=6.0, height=6.0, plane="xy", cell_size=0.25, section_size=1.0)

        kinematics.update(cfg.ready_pose)
        self.root_height = self._standing_height(kinematics, visuals)
        scene.add_frame("/robot", show_axes=False, position=(0.0, 0.0, self.root_height))
        scene.add_frame("/forward", axes_length=0.35, axes_radius=0.008, position=(0.0, 0.0, 0.002))
        positions, quats = kinematics.poses()
        self.link_handles = {}
        for i, name in enumerate(kinematics.links):
            if name in visuals:
                vertices, faces, color = visuals[name]
                self.link_handles[i] = scene.add_mesh_simple(
                    f"/robot/{name}", vertices, faces, color=color,
                    position=positions[i], wxyz=quats[i])

        self.gizmos = {}
        if input_mode == "browser":
            for side in self.arms:
                gizmo = scene.add_transform_controls(
                    f"/robot/{side}_target", scale=0.2, line_width=3.0,
                    disable_rotations=side == "left" and not left_wrist, visible=False)
                gizmo.on_update(self._gizmo_callback(side, gizmo))
                self.gizmos[side] = gizmo

        self.server.on_client_connect(self._on_client)
        self._build_gui()
        self._thread = threading.Thread(target=self._loop, name="tahiti_sim_viewer", daemon=True)
        self._thread.start()

    @staticmethod
    def _standing_height(kinematics: Kinematics, visuals) -> float:
        lowest = np.inf
        for side in SIDES:
            link = f"{side}_ankle_roll_link"
            p, R = kinematics.link_pose(link)
            lowest = min(lowest, float(np.min((visuals[link][0] @ R.T + p)[:, 2])))
        return -lowest

    def _gizmo_callback(self, side: str, gizmo):
        def on_update(_) -> None:
            self.source.set_goal(side, np.asarray(gizmo.position, dtype=float),
                                 _wxyz_to_rotation(gizmo.wxyz))
        return on_update

    @staticmethod
    def _on_client(client) -> None:
        client.camera.position = (1.7, -1.5, 1.55)
        client.camera.look_at = (0.1, 0.0, 1.05)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    def _build_gui(self) -> None:
        gui = self.server.gui
        gui.add_markdown("### SIMULATION\nNo robot is connected.")
        self.status = gui.add_markdown("**State:** starting")
        self.main_button = gui.add_button("Start following", color="green")
        self.main_button.on_click(lambda _: self._press_main())
        self.freeze_button = gui.add_button("Freeze", color="yellow")
        self.freeze_button.on_click(lambda _: self.source.press_freeze())
        if self.input_mode == "browser":
            loss = gui.add_checkbox("Simulate tracking loss", False,
                                    hint="Stops the hand data, as if the headset lost your hands")
            loss.on_update(lambda _: setattr(self.source, "tracking", not loss.value))
            gui.add_markdown("Press **Start following**, then drag the arrows at each hand.")
        else:
            gui.add_markdown("Enter VR on the Vision Pro. It follows as soon as both hands are "
                             "tracked; hands out of view sends the arms home.")
        self.readout = gui.add_markdown("")
        gui.add_button("Quit simulation", color="red").on_click(lambda _: self.quit_requested.set())

    def _press_main(self) -> None:
        snap = self._latest
        if snap is not None:
            self.user_stopped = snap["state"] != State.HOLD
        if snap is not None and snap["state"] == State.HOLD:
            blocker = self.source.start_blocker(time.monotonic())
            if blocker:
                self.message = blocker
                print(f"[sim] not started: {blocker}", flush=True)
                return
            if self.before_start is not None:
                self.before_start()
        self.message = ""
        self.source.press_toggle()

    def _status_text(self, snap: dict, now: float) -> str:
        lines = [f"**State:** {snap['state'].value}"]
        if isinstance(self.source, AVPSource):
            health = self.source.health(now)
            lines += [f"**Vision Pro:** {'connected' if self.source.connected() else 'NOT CONNECTED'}",
                      f"**In VR:** {'yes' if self.source.in_vr(now) else 'NO'}",
                      f"**Left hand:** {health['left']}", f"**Right hand:** {health['right']}"]
        else:
            lines.append(f"**Hand data:** {'ok' if snap['hands_ok'] else 'LOST'}")
        if snap["state"] != State.HOLD:
            self.message = ""
        if self.message:
            lines.append(f"**Not started:** {self.message}")
        return "  \n".join(lines)

    def publish(self, snapshot: dict) -> None:
        self._latest = snapshot

    def _sync_gizmos(self, engaged: bool, was_engaged: bool) -> None:
        for side, gizmo in self.gizmos.items():
            if not engaged or not was_engaged:
                goal = self.source.goal(side)
                if goal is not None:
                    gizmo.position = goal[0]
                    gizmo.wxyz = _rotation_to_wxyz(goal[1])
            gizmo.visible = engaged

    def _readout_text(self, snap: dict) -> str:
        q, names = snap["q"], self.ik_model.joints
        margins = []
        for k, name in enumerate(names):
            value = q[self.cfg.index(name)]
            margins.append((min(value - self.ik_model.lower[k], self.ik_model.upper[k] - value), name))
        margins.sort()
        lines = ["| Hand | Target error |", "|---|---|"]
        for side in self.arms:
            goal = self.source.goal(side) if self.input_mode == "browser" else None
            error = "n/a" if goal is None else f"{np.linalg.norm(goal[0] - snap['hands'][side]) * 100:.1f} cm"
            lines.append(f"| {side} | {error} |")
        lines += ["", f"**Self-collision clearance:** {snap['clearance'] * 1000:.0f} mm", "",
                  "**Closest to a joint limit:**", ""]
        lines += [f"- {name.removesuffix('_joint')}: {np.degrees(margin):.0f}°" for margin, name in margins[:3]]
        return "\n".join(lines)

    def _loop(self) -> None:
        was_engaged = False
        last_text = 0.0
        while not self._halt.wait(1.0 / VIEWER_HZ):
            snap = self._latest
            if snap is None:
                continue
            state = snap["state"]
            engaged = state == State.ENGAGED
            try:
                with self.server.atomic():
                    for i, handle in self.link_handles.items():
                        handle.position = snap["positions"][i]
                        handle.wxyz = snap["quats"][i]
                    self._sync_gizmos(engaged, was_engaged)
                was_engaged = engaged
                now = time.monotonic()
                if now - last_text > 0.2:
                    last_text = now
                    self.status.content = self._status_text(snap, now)
                    self.main_button.label = {State.HOLD: "Start following", State.FROZEN: "Send arms home"}.get(state, "Stop (arms home)")
                    self.main_button.disabled = state == State.DISENGAGING
                    self.readout.content = self._readout_text(snap)
            except Exception as e:
                if not self._halt.is_set():
                    print(f"[sim] viewer update failed: {e}", flush=True)

    @property
    def port(self) -> int:
        return self.server.get_port()

    def close(self) -> None:
        self._halt.set()
        self._thread.join(timeout=1.0)
        self.server.stop()


def _log_notes(ctl, viewer=None) -> None:
    for note in ctl.notes:
        text = note.replace("Pico", "Vision Pro").replace(" [r]", " Start following")
        print(f"[sim] {text}", flush=True)
        if viewer is not None and "ignored" in text:
            viewer.message = text
    ctl.notes.clear()


def _start_headset(args, arms, cfg, kinematics):
    """TeleVuer forks a server, so this runs before any viewer thread starts."""
    from .vr_scene import VRRobot, shoulder_positions

    cert, key = cert_paths()
    if not cert.exists() or not key.exists():
        raise SystemExit(f"TLS certificate not found at {cert}: run teleop/tahiti/make_avp_cert.sh first")
    static_dir = tempfile.TemporaryDirectory(prefix="tahiti_vuer_")
    os.chdir(static_dir.name)
    tv = VRRobot(load_visuals(MAX_FACES_PER_LINK_VR), kinematics.links,
                 shoulder_positions(kinematics, cfg.ready_pose), cert_file=str(cert), key_file=str(key))
    retarget = cfg.section("retarget")
    source = AVPSource(tv, arms, mapping=args.map, finger_teleop=not args.no_fingers, glitch_pos=float(retarget["glitch_pos_jump"]),
                       glitch_rot=float(retarget["glitch_rot_jump"]))
    return tv, source, static_dir


def _headset_urls(port: int) -> list[str]:
    out = subprocess.run(["ip", "-4", "-o", "addr", "show", "scope", "global"],
                         capture_output=True, text=True).stdout
    ips = [line.split()[3].split("/")[0] for line in out.splitlines()]
    return [f"https://{ip}:{port}/" for ip in ips if not ip.startswith("172.17.")]


HEADSET_TITLES = {State.HOLD: "READY", State.ENGAGING: "STARTING", State.ENGAGED: "FOLLOWING YOUR HANDS",
                  State.FROZEN: "FROZEN", State.DISENGAGING: "ARMS GOING HOME"}


def _headset_overlay(ctl, source: AVPSource, now: float, auto: bool, calibrated: bool) -> list[str]:
    lines = [HEADSET_TITLES.get(ctl.state, ctl.state.value.upper())]
    if ctl.state == State.HOLD:
        blocker = source.start_blocker(now)
        if blocker:
            lines += textwrap.wrap(blocker, 46)
        elif auto:
            lines.append("Starting...")
        else:
            lines.append("Stopped from the web page")
    elif ctl.state in (State.ENGAGING, State.ENGAGED):
        lines.append("Hands out of view: arms go home")
    return lines


AUTO_START_AFTER_S = 0.5   # both hands steadily tracked this long
STRETCH_HOLD_S = 1.0
STRETCH_STILL_M = 0.03     # wrists must stay this still while held


def _auto_start(args, ctl, source: AVPSource, viewer, operator: dict, now: float) -> None:
    """Start following as soon as you are in VR with both hands tracked."""
    if (args.manual_start or viewer.user_stopped or ctl.state != State.HOLD
            or source.start_blocker(now) is not None):
        operator["ready_since"] = None
        return
    if operator["ready_since"] is None:
        operator["ready_since"] = now
    elif now - operator["ready_since"] >= AUTO_START_AFTER_S:
        operator["ready_since"] = None
        viewer._press_main()


def run(args, stop: threading.Event | None = None, on_ready=None) -> int:
    if "merai" in sys.modules:
        raise RuntimeError("the robot client is loaded: refusing to run a simulation")
    stop = stop or threading.Event()
    arms = SIDES if args.arms == "both" else (args.arms,)
    cfg, ik_model = build_tahiti(waist=args.waist, left_wrist=not args.hold_left_wrist,
                                 left_wrist_roll=not args.hold_left_wrist)
    visuals = load_visuals()

    kinematics = Kinematics(cfg.joint_names)
    tv = static_dir = None
    if args.input == "avp":
        tv, source, static_dir = _start_headset(args, arms, cfg, kinematics)
    sink = SimUpperBodySink(cfg, gravity=False)
    sink.q = cfg.ready_pose.copy()
    sink.q_hang = cfg.ready_pose.copy()
    ctl = build_controller(cfg, ik_model, sink, arms=arms, vel_scale=args.vel_scale,
                           wrist_max_vel=args.wrist_max_vel,
                           mapping=args.map, left_wrist=not args.hold_left_wrist)
    if args.input == "browser":
        source = BrowserSource(arms, ctl.dt)
    voice = converter = None
    if args.gemini or args.voice_convert:
        from .voice_chat import Subtitles, VoiceChat

        subtitles = Subtitles(tv)
        sim_log = lambda text: print(f"[sim] {text}", flush=True)  # noqa: E731
        if args.gemini:
            voice = VoiceChat(subtitles, audio="local", speak=args.gemini_speak, frame_source=None,
                              monitor=False, log=sim_log)
        if args.voice_convert:
            from .voice_convert import VoiceConvert

            converter = VoiceConvert(subtitles, voice=args.voice_convert, out="local", log=sim_log)

    viewer = Viewer(cfg, ik_model, kinematics, visuals, source, arms, not args.hold_left_wrist,
                    args.input, args.host, args.port)
    operator = {"pose": None, "calibrated": False, "ready_since": None, "stretch_since": None}
    if tv is not None and args.map == "direct":
        def use_body(pose, measured: bool) -> None:
            scale = apply_to_controller(ctl, pose)
            source.hold_operator(pose)
            tv.place_on_operator(pose, scale)
            operator.update(pose=pose, calibrated=measured)
            print(f"[sim] {'calibrated' if measured else 'estimated'}: arm {pose.arm_length:.2f} m, shoulders "
                  f"{2 * pose.half_width:.2f} m apart, robot/you scale {scale:.2f}", flush=True)

        def before_start() -> None:
            pose, _ = source.operator_pose()
            if pose is not None:
                use_body(pose, True)
            else:
                use_body(estimate(source._latest["head"], operator["pose"]), False)
        viewer.before_start = before_start
    try:
        ctl.start(time.monotonic())
        _log_notes(ctl)
        host = "localhost" if args.host in ("127.0.0.1", "localhost") else args.host
        print(f"[sim] open  http://{host}:{viewer.port}  in your browser. No robot is connected.", flush=True)
        if tv is not None:
            for url in _headset_urls(int(tv.vuer.port)):
                print(f"[sim] face forward, then on the Vision Pro open  {url}", flush=True)
        if on_ready is not None:
            on_ready(dict(viewer=viewer, source=source, ctl=ctl, sink=sink, kinematics=kinematics))

        clearance = ctl.ik.min_collision_distance()
        fingers = FingerRetarget() if isinstance(source, AVPSource) and source.finger_teleop else None
        tick = 0
        last_health = None
        next_t = time.perf_counter()
        while not stop.is_set() and not viewer.quit_requested.is_set():
            now = time.monotonic()
            if isinstance(source, BrowserSource):
                engaged = ctl.state == State.ENGAGED
                source.accepting = engaged
                if not engaged:
                    for side in arms:
                        pose = ctl.ik.hand_pose(side)
                        source.align(side, pose.translation(), pose.rotation().as_matrix())
            info = ctl.tick(now, source.read(now))
            _log_notes(ctl, viewer)
            if isinstance(source, AVPSource):
                if tick % 5 == 0:
                    if not source.in_vr(now):
                        viewer.user_stopped = False    # a new VR session starts on its own again
                    _auto_start(args, ctl, source, viewer, operator, now)
                    if args.map == "direct" and ctl.state == State.ENGAGED and not operator["calibrated"]:
                        # Fit your size as soon as you hold the stretch pose, no pinch needed.
                        pose, _ = source.operator_pose()
                        start = operator["stretch_since"]
                        if pose is None or (start is not None and max(
                                np.linalg.norm(source._latest[s][:3, 3] - start[1][s]) for s in ("left", "right"))
                                > STRETCH_STILL_M):
                            operator["stretch_since"] = None
                        elif start is None:
                            operator["stretch_since"] = (now, {s: source._latest[s][:3, 3].copy()
                                                               for s in ("left", "right")})
                        elif now - start[0] >= STRETCH_HOLD_S:
                            use_body(pose, True)
                    tv.set_status(_headset_overlay(ctl, source, now, not args.manual_start and
                                                   not viewer.user_stopped, operator["calibrated"]))
                    if ctl.state == State.HOLD and source.in_vr(now):
                        tv.follow_head(source._latest["head"])
                if tick % 50 == 0:
                    health = dict(source.health(now), connected=source.connected(), in_vr=source.in_vr(now))
                    if health != last_health:
                        last_health = health
                        print(f"[sim] headset: {'connected' if health['connected'] else 'NOT CONNECTED'}, "
                              f"{'in VR' if health['in_vr'] else 'not in VR'}, "
                              f"left hand {health['left']}, right hand {health['right']}", flush=True)
            q = info.q_meas if info.q_meas is not None else info.q
            if tick % 20 == 0:
                clearance = ctl.ik.min_collision_distance()
            if fingers is not None and tick % 3 == 0 and ctl.state == State.ENGAGED:
                # Like the real hands: follow while engaged, otherwise keep the last grip.
                for side in arms:
                    fingers.update(side, source.finger_joints(side, now), now)
            if tick % 3 == 0:
                if fingers is not None:
                    for side in arms:
                        kinematics.set_fingers(urdf_angles(side, fingers.closed[side]))
                kinematics.update(q)
                positions, quats = kinematics.poses()
                if tv is not None:
                    tv.publish(positions, quats)
                viewer.publish(dict(state=ctl.state, q=q.copy(), positions=positions, quats=quats,
                                    hands={side: kinematics.hand(side)[0] for side in arms},
                                    hands_ok=info.pico_ok, clearance=clearance))
            tick += 1
            next_t += ctl.dt
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.1:
                next_t = time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()
        if voice is not None:
            voice.close()
        if converter is not None:
            converter.close()
        if tv is not None:
            tv.close()
        if static_dir is not None:
            os.chdir(REPO_ROOT)
            static_dir.cleanup()
    print("[sim] stopped", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    # Vuer's config library reads sys.argv on import.
    sys.argv = sys.argv[:1]
    return run(args)
