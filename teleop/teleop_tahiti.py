#!/usr/bin/env python3
"""Teleoperate the Tahiti D1's arms from an Apple Vision Pro.

    Vision Pro --Wi-Fi--> this laptop (TeleVuer + IK) --merai DDS--> robot (WALK_TELEOP)
    Vision Pro <--------- this laptop <--- head camera (merai Camera) <--- robot

The walking policy keeps balance and owns the legs and gains. This program sends
arm and head position targets (and, with --pedals, walking velocity from the TFRP rudder
pedals) and never changes the robot's mode.

Keys: [r] start/stop following   [f] freeze   [q] arms home and quit
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import select
import signal
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VIDEO_LOST_S = 1.0
VIDEO_BACK_S = 0.5      # video fresh this long after a video freeze: resume on its own
CERT_HELP = "run teleop/tahiti/make_avp_cert.sh first"
DEFAULT_OPERATOR_VOICE = "omega"   # --voice-mode operator without --voice-convert


def parse_args():
    parser = argparse.ArgumentParser(description="Tahiti D1 teleop from an Apple Vision Pro")
    parser.add_argument("--arms", choices=["both", "right", "left"], default="both")
    parser.add_argument("--video", choices=["webrtc", "jpeg"], default="webrtc",
                        help="webrtc (default): the headset takes the camera's H.264 stream straight from the robot "
                             "(teleimager, capped at 3 Mbit/s in its config); this laptop only relays the handshake, so "
                             "the headset needs no robot certificate. Falls back to jpeg by itself if that fails. "
                             "jpeg: the laptop forwards the camera's JPEGs (about 19 Mbit/s of Wi-Fi, which stalled "
                             "the robot's joint data)")
    parser.add_argument("--flip-joints", default="",
                        help="comma separated joints that turn the opposite way to the robot model: commands and "
                             "readings are mirrored for them (e.g. right_wrist_yaw_joint,left_wrist_yaw_joint, as "
                             "tahiti-d1-004 had until its config was fixed on 2026-11-27). "
                             "teleop/tahiti/check_wrists.py --camera checks the wrists")
    parser.add_argument("--record-wrists", action="store_true",
                        help="write wrist commands vs the robot's measured wrists at 100 Hz to "
                             "~/.cache/xr_teleoperate/wrists-<time>.csv (for diagnosing jerky wrists)")
    parser.add_argument("--wrist-max-vel", type=float, default=None, metavar="RAD_S",
                        help="cap the wrist joints only at this speed (e.g. 0.8): smoother, a few deg less "
                             "accurate. Default: the arms' speed")
    parser.add_argument("--vel-scale", type=float, default=0.5,
                        help="fraction of the IK joint speed limits, in (0, 1] (default 0.5)")
    parser.add_argument("--map", choices=["relative", "direct"], default="relative",
                        help="relative (default): only your motion after [r] is applied. "
                             "direct: your hand pose relative to your shoulder is copied")
    parser.add_argument("--waist", action="store_true", help="let the IK use waist yaw (off by default)")
    parser.add_argument("--hold-left-wrist", action="store_true",
                        help="hold the left wrist (roll, pitch, yaw) at home; the left arm follows hand position only")
    # Old flags: the left wrist is driven by default now.
    parser.add_argument("--left-wrist", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--left-wrist-roll", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--display-mode", choices=["immersive", "ego", "pass-through"], default="immersive",
                        help="immersive (default): the head camera fills your view, as if looking out of "
                             "the robot's head. ego: the camera on a screen ahead. pass-through: no camera")
    parser.add_argument("--keys-only", action="store_true",
                        help="direct map: start/stop only with [r], no headset gestures")
    parser.add_argument("--no-robot-view", action="store_true",
                        help="pass-through: do not draw the robot (from its measured joints) over you in VR")
    parser.add_argument("--head-axes", choices=["normal", "swapped"], default="normal",
                        help="normal (default): head_yaw_joint turns, head_pitch_joint nods. swapped: for a "
                             "robot whose config has them the other way (d1-004 on 2026-11-25). "
                             "teleop/tahiti/check_head.py tells which one the robot needs")
    parser.add_argument("--no-head", action="store_true",
                        help="keep the robot's head still (by default it follows your head)")
    parser.add_argument("--no-hands", action="store_true",
                        help="do not drive the Inspire hands (they keep their current pose)")
    parser.add_argument("--hand-force", type=int, default=1000,
                        help="Inspire grip force limit per finger, grams-force 0..3000 (default 1000)")
    parser.add_argument("--hand-speed", type=int, default=1000, help="Inspire finger speed 0..1000")
    parser.add_argument("--hand-backend", choices=["merai", "inspire"], default="merai",
                        help="merai: the robot's hand service (merai_manip.Hands). inspire: the Inspire SDK's "
                             "DDS topics rt/inspire_hand/* (inspire_hand_ws), via .venv-inspire")
    parser.add_argument("--inspire-domain", type=int, default=0, help="DDS domain of the Inspire driver (default 0)")
    parser.add_argument("--hand-driver", action="store_true",
                        help="inspire backend: also run the Inspire Modbus TCP driver from this laptop")
    parser.add_argument("--left-hand-ip", default="192.168.123.210")
    parser.add_argument("--right-hand-ip", default="192.168.123.211")
    parser.add_argument("--pedals", action="store_true",
                        help="walk with the Thrustmaster TFRP rudder pedals: right toe brake forward, left toe "
                             "brake backward, rudder (slide) turns. Only while the arms follow you and the video "
                             "is live; anything else stops the robot")
    parser.add_argument("--pedals-dir", default=None,
                        help="the tfrp-pedal-drive folder (default $TFRP_PEDALS or "
                             "~/Downloads/tfrp-pedal-drive-2026-11-23/tfrp-pedal-drive)")
    parser.add_argument("--walk-max-vx", type=float, default=0.3, metavar="M_S",
                        help="full toe brake = this speed, forward and backward (default 0.3, at most 0.6)")
    parser.add_argument("--walk-max-yaw", type=float, default=0.3, metavar="RAD_S",
                        help="full rudder = this turn rate (default 0.3, at most 0.7)")
    parser.add_argument("--rudder-turn", choices=["left-foot-right", "left-foot-left"], default="left-foot-right",
                        help="left-foot-right (default): left foot forward turns the robot right, right foot "
                             "forward turns it left. left-foot-left: the other way (aircraft style)")
    parser.add_argument("--walk-ramp", type=float, default=1.0, metavar="S",
                        help="seconds from stand to full speed and back, on top of the robot's own ramp (default 1.0)")
    parser.add_argument("--gemini", action="store_true",
                        help="Gemini Live hears the person (the robot's mic) and suggests what you could say; "
                             "both as subtitles in the headset, the person's voice on this laptop's speakers. "
                             "Gemini is silent: you answer (see --voice-convert). Needs GEMINI_API_KEY and "
                             "merai_audio on the robot")
    parser.add_argument("--gemini-speak", action="store_true",
                        help="Gemini answers aloud through the robot's speaker, as the robot (not with --voice-convert)")
    parser.add_argument("--gemini-model", default=None, help="Gemini Live model (default: see voice_chat.py)")
    parser.add_argument("--gemini-voice", default=None, help="Gemini voice name with --gemini-speak (default Puck)")
    parser.add_argument("--gemini-prompt", default=None, help="Gemini's system instruction (default: see voice_chat.py)")
    parser.add_argument("--gemini-no-vision", action="store_true",
                        help="Gemini does not see the head camera (default: about one frame a second)")
    parser.add_argument("--gemini-no-monitor", action="store_true",
                        help="do not play the robot's mic on this laptop's speakers")
    parser.add_argument("--voice-mode", choices=["operator", "gemini"], default=None,
                        help="one switch for the whole voice setup. operator: you talk through the robot in a "
                             "converted voice (--voice-convert, default omega) while Gemini listens and suggests "
                             "replies as subtitles. gemini: Gemini Live hears the person and answers aloud "
                             "through the robot's speaker, as the robot. Both: the person on this laptop's "
                             "speakers and both sides as subtitles in the headset")
    parser.add_argument("--voice-convert", default=None, metavar="VOICE",
                        help="speak as the robot: your mic, converted live to VOICE (a voice_clone preset such as "
                             "puck or kore, or a 5-25 s WAV), out of the robot's speaker. Wear a headset. Needs "
                             "voice_clone set up (../manipulation/voice_clone or $VOICE_CLONE) and a CUDA GPU")
    parser.add_argument("--voice-mic", default=None, metavar="SOURCE",
                        help="PipeWire source for --voice-convert (default: the system's default mic; list them "
                             "with voice_convert.py --list)")
    parser.add_argument("--interface", default=None, help="DDS network interface (default $MERAI_INTERFACE)")
    parser.add_argument("--domain-id", type=int, default=None, help="DDS domain (default $MERAI_DOMAIN_ID)")
    args = parser.parse_args()
    if args.voice_mode == "operator":
        if args.gemini_speak:
            parser.error("--voice-mode operator: you have the robot's speaker; drop --gemini-speak")
        args.gemini = True
        args.voice_convert = args.voice_convert or DEFAULT_OPERATOR_VOICE
    elif args.voice_mode == "gemini":
        if args.voice_convert:
            parser.error("--voice-mode gemini: Gemini has the robot's speaker; drop --voice-convert")
        args.gemini = args.gemini_speak = True
    if args.gemini_speak and args.voice_convert:
        parser.error("--gemini-speak and --voice-convert both want the robot's speaker: pick one")
    if args.gemini_speak:
        args.gemini = True
    if not 0.0 < args.vel_scale <= 1.0:
        parser.error("--vel-scale must be in (0, 1]")
    # The walking policy's operator limits (merai_policy.yaml: lin_vel_x -0.6..0.7, ang_vel_z +-0.7).
    if not 0.0 < args.walk_max_vx <= 0.6:
        parser.error("--walk-max-vx must be in (0, 0.6]")
    if not 0.0 < args.walk_max_yaw <= 0.7:
        parser.error("--walk-max-yaw must be in (0, 0.7]")
    if args.walk_ramp < 0.0:
        parser.error("--walk-ramp must be >= 0")
    args.interface = args.interface if args.interface is not None else os.environ.get("MERAI_INTERFACE", "")
    if args.domain_id is None:
        if not os.environ.get("MERAI_DOMAIN_ID"):
            parser.error("set MERAI_DOMAIN_ID (33 for tahiti-d1-002) or pass --domain-id")
        args.domain_id = int(os.environ["MERAI_DOMAIN_ID"])
    return args


# Vuer's config library reads sys.argv on import, so parse ours first and hide it.
ARGS = parse_args()
sys.argv = sys.argv[:1]

from teleop.tahiti.voice_chat import load_env_file  # noqa: E402
from teleop.tahiti.robot import add_sdk_to_path, build_controller, build_tahiti

load_env_file()     # the repo's .env (GEMINI_API_KEY, MERAI_CAMERA_HOST, ...); the shell's values win
add_sdk_to_path()

from merai_teleop.controller import Abort, State
from merai_teleop.model import SIDES
from merai_teleop.output import SinkAbort, UpperBodySink

from teleop.tahiti.vuer_bridge import TahitiVuer
from teleop.tahiti.calibration import apply_to_controller, estimate, wrist_offsets_deg
from teleop.tahiti.fingers import FingerRetarget, urdf_angles
from teleop.tahiti.head import PITCH as HEAD_PITCH, YAW as HEAD_YAW, HeadFollower
from teleop.tahiti.inspire import InspireOutput
from teleop.tahiti.avp import (AVPSource, HeadsetVideo, camera_info, cert_paths, headset_url,
                               switch_camera_on)


def interface_ip(interface: str) -> str:
    if interface:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show", "dev", interface],
                             capture_output=True, text=True).stdout.split()
        if "inet" in out:
            return out[out.index("inet") + 1].split("/")[0]
    return "<this-laptop-ip>"


class Keyboard:
    """Single-key input. cbreak mode keeps Ctrl-C working as SIGINT."""

    def __init__(self, on_key) -> None:
        self.on_key = on_key
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self._run, name="tahiti_keyboard", daemon=True)

    def _run(self) -> None:
        while not self.halt.is_set():
            if select.select([self.fd], [], [], 0.1)[0]:
                self.on_key(os.read(self.fd, 1).decode(errors="ignore").lower())

    def start(self) -> None:
        tty.setcbreak(self.fd)
        self.thread.start()

    def stop(self) -> None:
        self.halt.set()
        self.thread.join(timeout=0.5)
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)


class _Tee:
    """Everything printed also goes to a log file (latest run: ~/.cache/xr_teleoperate/teleop-latest.log)."""

    def __init__(self, stream, file) -> None:
        self.stream, self.file = stream, file

    def write(self, text: str) -> int:
        self.file.write(text.replace("\r", ""))
        self.file.flush()
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_log_file() -> Path:
    folder = Path.home() / ".cache" / "xr_teleoperate"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / time.strftime("teleop-%Y%m%d-%H%M%S.log")
    file = open(path, "a", buffering=1)
    sys.stdout, sys.stderr = _Tee(sys.stdout, file), _Tee(sys.stderr, file)
    latest = folder / "teleop-latest.log"
    latest.unlink(missing_ok=True)
    latest.symlink_to(path.name)
    return path


def log(message: str) -> None:
    print(f"[tahiti] {message.replace('Pico', 'Vision Pro')}", flush=True)


def drain_notes(ctl) -> None:
    for note in ctl.notes:
        log(note)
    ctl.notes.clear()


def run_shutdown(ctl) -> None:
    """Slew the arms back to READY, then let the policy hold them."""
    ctl.request_shutdown(time.monotonic())
    while not ctl.done and ctl.state == State.SHUTDOWN:
        ctl.tick(time.monotonic(), None)
        drain_notes(ctl)
        time.sleep(ctl.dt)


AUTO_START_AFTER_S = 0.5 # both hands tracked this long: start
OUT_OF_RANGE_RAD = 0.3   # a driven joint this far past its limits blocks the start
STRETCH_HOLD_S = 1.0     # arms forward and still this long: refit your size
STRETCH_STILL_M = 0.03   # wrists must stay within this during the hold
HEADSET_TITLES = {State.HOLD: "READY", State.ENGAGING: "STARTING", State.ENGAGED: "FOLLOWING YOUR HANDS",
                  State.FROZEN: "FROZEN", State.DISENGAGING: "ARMS GOING HOME"}


def headset_lines(ctl, source, now: float, gestures: bool, gesture: dict, walker=None) -> list[str]:
    import textwrap

    lines = ["REAL ROBOT: " + HEADSET_TITLES.get(ctl.state, ctl.state.value.upper())]
    if walker is not None and walker.sent != (0.0, 0.0):
        vx, yaw = walker.sent
        lines.append(f"WALKING {vx:+.2f} m/s  turn {yaw:+.2f}")
    elif walker is not None and walker.pedal_status != "DRIVING":
        lines += textwrap.wrap("Pedals: " + walker.pedal_status, 46)[:2]
    if ctl.state == State.HOLD:
        blocker = source.start_blocker(now)
        if getattr(ctl.sink, "paused", False):
            lines += ["Robot is in WALK_DECOUPLED, not WALK_TELEOP", "On the pad: LB + D-pad right"]
        elif blocker:
            lines += textwrap.wrap(blocker, 46)
        elif not gestures:
            lines.append("Arms straight forward, then [r] on the laptop")
        elif gesture.get("bad"):
            lines += textwrap.wrap("NOT STARTING: " + gesture["bad"], 46)[:3]
        elif not gesture["armed"]:
            lines.append("Stopped. To start: hands out of view, then back")
        else:
            lines.append("Starting...")
    elif ctl.state in (State.ENGAGING, State.ENGAGED):
        lines.append("Stop: pinch thumb + index, both hands, 1 s" if gestures else "[r] on the laptop stops")
    elif ctl.state == State.FROZEN:
        lines += ["Video lost: resumes when it is back", "Pinch both hands 1 s: arms home"] if gestures \
            else ["[r] on the laptop: arms home"]
    return lines


def main() -> int:
    args = ARGS
    if not sys.stdin.isatty():
        print("teleop_tahiti needs a terminal for its start/stop keys", file=sys.stderr)
        return 2
    cert, key = cert_paths()
    if not cert.exists() or not key.exists():
        print(f"TLS certificate not found at {cert}: {CERT_HELP}", file=sys.stderr)
        return 2
    log(f"log file: {start_log_file()}")
    log("command: " + " ".join(sys.argv))

    arms = SIDES if args.arms == "both" else (args.arms,)
    cfg, ik_model = build_tahiti(waist=args.waist, left_wrist=not args.hold_left_wrist,
                                 left_wrist_roll=not args.hold_left_wrist)
    use_video = args.display_mode != "pass-through"
    image_shape = (480, 640)
    camera = None
    if use_video:
        camera_errors = (ConnectionError, OSError, TimeoutError, RuntimeError, ImportError)
        try:
            camera = camera_info()
        except camera_errors as first:
            log(f"camera not answering ({first}): switching it on")
            try:
                switch_camera_on(args.interface, args.domain_id)
                camera = camera_info()
            except camera_errors as e:
                log(f"NO VIDEO: {e}")
                log("continuing without the camera (on the laptop: python3 tools/services.py camera "
                    "restart in merai_sdk2; MERAI_CAMERA_HOST=<robot ip> if the robot moved)")
                use_video = False
    if camera is not None:
        image_shape = (int(camera["height"]), int(camera["width"]))

    # Vuer serves its working directory to the network at /static, so give it an empty one.
    empty_static_dir = tempfile.TemporaryDirectory(prefix="tahiti_vuer_")
    os.chdir(empty_static_dir.name)

    # TeleVuer forks its server, so it starts before any SDK thread exists.
    # The headset page is always ours (Vuer's own page draws nothing on the Vision Pro):
    # the robot from its measured joints, over you, and the head camera on a screen ahead.
    robot_view = not args.no_robot_view
    from teleop.tahiti.sim import MAX_FACES_PER_LINK_VR, Kinematics, load_visuals
    from teleop.tahiti.vr_scene import VRRobot, shoulder_positions

    kinematics = Kinematics(cfg.joint_names)
    tv = VRRobot(load_visuals(MAX_FACES_PER_LINK_VR), kinematics.links,
                 shoulder_positions(kinematics, cfg.ready_pose), cert_file=str(cert), key_file=str(key))
    webrtc_url = None
    if use_video and args.video == "webrtc":
        if camera and camera.get("webrtc_port"):
            webrtc_url = f"https://{camera['host']}:{camera['webrtc_port']}/offer"
            log(f"video: WebRTC (H.264) from the robot straight to the headset ({webrtc_url}; "
                f"this laptop relays only the handshake)")
        else:
            log("video: the camera server offers no WebRTC stream: JPEG through the laptop")
    gemini_vision = args.gemini and use_video and not args.gemini_no_vision
    tv.set_view(args.display_mode if use_video else "ego", camera, webrtc_url, vision=gemini_vision)
    retarget = cfg.section("retarget")
    source = AVPSource(tv, arms, mapping=args.map, glitch_pos=float(retarget["glitch_pos_jump"]),
                       glitch_rot=float(retarget["glitch_rot_jump"]), finger_teleop=not args.no_hands)
    fingers = FingerRetarget()
    hands = None
    if not args.no_hands:
        try:
            hands = InspireOutput(arms, backend=args.hand_backend, interface=args.interface,
                                  domain_id=args.domain_id, speed=args.hand_speed, force=args.hand_force,
                                  log=log, inspire_domain=args.inspire_domain, driver=args.hand_driver,
                                  left_ip=args.left_hand_ip, right_ip=args.right_hand_ip)
        except TimeoutError as e:
            log(f"Inspire hands not driven: {e}")
    feed = HeadsetVideo(tv, image_shape, "webrtc" if webrtc_url else "jpeg", log=log) if use_video else None
    voice = converter = None
    if args.gemini or args.voice_convert:
        # Each in its own process: the network, audio and GPU never touch this loop. Both start
        # now, hands-free, and share the subtitle area under the picture.
        from teleop.tahiti.voice_chat import Subtitles, VoiceChat

        subtitles = Subtitles(tv)
        if args.gemini_speak:
            log("voice: Gemini answers the person aloud through the robot's speaker; both sides as subtitles")
        elif args.voice_convert:
            log(f"voice: you speak through the robot as {args.voice_convert}"
                + ("; Gemini listens and suggests replies as subtitles" if args.gemini else ""))
        if args.gemini:
            voice = VoiceChat(subtitles, audio="robot", interface=args.interface, domain_id=args.domain_id,
                              model=args.gemini_model, voice=args.gemini_voice, prompt=args.gemini_prompt,
                              speak=args.gemini_speak, frame_source=tv.latest_vision_jpeg if gemini_vision else None,
                              monitor=not args.gemini_no_monitor, log=log)
        if args.voice_convert:
            from teleop.tahiti.voice_convert import VoiceConvert

            converter = VoiceConvert(subtitles, voice=args.voice_convert, mic=args.voice_mic,
                                     interface=args.interface, domain_id=args.domain_id, log=log)
    sink = UpperBodySink(cfg, interface=args.interface, domain_id=args.domain_id,
                         low_rate=True, wait_walk=True)
    ctl = build_controller(cfg, ik_model, sink, arms=arms, vel_scale=args.vel_scale,
                           wrist_max_vel=args.wrist_max_vel,
                           mapping=args.map, left_wrist=not args.hold_left_wrist)
    # The head rides along in every upper-body command the controller sends.
    # It follows your head while the arms follow your hands, and eases home otherwise
    # (including while the arms are walked home on exit).
    walker = None
    if args.pedals:
        from teleop.tahiti.walk import PedalWalk

        walker = PedalWalk(sink.robot, max_vx=args.walk_max_vx, max_yaw=args.walk_max_yaw,
                           ramp_s=args.walk_ramp, pedal_dir=args.pedals_dir, log=log, turn=args.rudder_turn)

    def stop_walking() -> None:
        if walker is not None:
            walker.stop()

    head = None if args.no_head else HeadFollower(cfg, swapped=args.head_axes == "swapped")
    if head is not None:
        send_arms = sink.robot.send_upper_body

        def send_with_head(positions):
            now = time.monotonic()
            following = ctl.state == State.ENGAGED and source.in_vr(now)
            send_arms({**positions, **head.update(source._latest["head"], following, now)})

        sink.robot.send_upper_body = send_with_head
    flipped = [name.strip() for name in args.flip_joints.split(",") if name.strip()]
    if flipped:
        # Joints wired opposite to the URDF: mirror them at the robot boundary, so the IK,
        # limits and the drawn robot all keep working in the model's convention.
        unknown = [name for name in flipped if name not in cfg.joint_names]
        if unknown:
            raise SystemExit(f"--flip-joints: unknown joint(s) {unknown}")
        flip_idx = [cfg.index(name) for name in flipped]
        log(f"joints mirrored (opposite to the robot model on this robot): {', '.join(flipped)}")
        send_model = sink.robot.send_upper_body
        sink.robot.send_upper_body = lambda positions: send_model(
            {name: (-value if name in flipped else value) for name, value in positions.items()})
        read_model = sink.read

        def read_flipped():
            q = read_model()
            if q is not None:
                q = q.copy()
                q[flip_idx] = -q[flip_idx]
            return q

        sink.read = read_flipped

    quit_requested = threading.Event()

    def on_key(key: str) -> None:
        if key == "q":
            quit_requested.set()
        elif key == "f":
            source.press_freeze()
        elif key == "r":
            blocker = source.start_blocker(time.monotonic()) if ctl.state == State.HOLD else None
            if blocker:
                log(f"not starting: {blocker}")
            elif ctl.state == State.HOLD and feed is not None and feed.age() > VIDEO_LOST_S:
                log("not starting: no live video from the robot")
            else:
                if ctl.state == State.HOLD and args.map == "direct":
                    pose, problem = source.operator_pose()
                    if pose is None:
                        log(f"not starting: {problem}")
                        return
                    calibrate(pose, measured=True)
                elif ctl.state in (State.ENGAGING, State.ENGAGED):
                    gesture["armed"] = False   # stopped on purpose: wait for hands to leave view
                source.press_toggle()

    def wrist_roll_report(side: str, info) -> str:
        """you / tgt / cmd / meas roll (rad) and the IK's orientation error (deg) for one hand."""
        pose = gesture["pose"]
        W = source._latest[side][:3, :3]
        reference = pose.hand_reference(side) if pose is not None else np.eye(3)
        rel = reference.T @ W                            # your wrist vs the handshake pose
        you = np.arctan2(rel[1, 0], rel[0, 0])           # roll about the forearm (wrist z)
        clutch = ctl.clutch[side]
        tgt = np.arctan2(clutch.R_tgt[2, 1], clutch.R_tgt[2, 2])   # robot hand roll about its x (fingers)
        achieved = ctl.ik.hand_pose(side).rotation().as_matrix()
        err = np.degrees(np.arccos(np.clip((np.trace(clutch.R_tgt.T @ achieved) - 1.0) / 2.0, -1.0, 1.0)))
        i = cfg.index(f"{side}_wrist_roll_joint")
        meas = "--" if info.q_meas is None else f"{info.q_meas[i]:+.2f}"
        return (f"you {you:+.2f} tgt {tgt:+.2f} cmd {info.q[i]:+.2f} meas {meas} err {err:.0f}deg "
                f"glide {clutch.blend:.2f} reanchor {clutch.reanchors} glitch {clutch.glitches}")

    def calibrate(pose, measured: bool = False) -> None:
        source.hold_operator(pose)
        scale = apply_to_controller(ctl, pose)
        if robot_view:
            tv.place_on_operator(pose, scale)
        if head is not None:
            head.set_forward(pose.forward)
        log(f"calibrated: arm scale {scale:.2f}")
        if measured:
            # How far your hands were from the handshake pose (0 = exactly the robot's straight hand).
            offsets = wrist_offsets_deg(pose)
            log("measured wrists vs handshake pose: " + ", ".join(f"{k} {v:.0f} deg" for k, v in offsets.items()))

    # Hands-free (direct map): starts as soon as both hands are tracked, sized from
    # your height; refits your size silently whenever your arms happen to be held
    # straight forward and still. Hands out of view sends the arms home; hands back
    # starts again. [r] still stops; then it waits for the hands to leave view.
    gestures = args.map == "direct" and not args.keys_only
    gesture = {"live_since": None, "armed": True, "measured": False, "stretch": None, "pose": None}

    lo, hi = cfg.margin_limits()

    def joints_out_of_range() -> str | None:
        """A driven joint reading far outside its limits: teleop would only trip the tracking check."""
        if ctl.q_meas is None:
            return None
        for name in cfg.ik_joints:
            i = cfg.index(name)
            value = float(ctl.q_meas[i])
            if not np.isfinite(value) or value < lo[i] - OUT_OF_RANGE_RAD or value > hi[i] + OUT_OF_RANGE_RAD:
                return (f"{name} reads {value:+.2f} rad, outside {lo[i]:+.2f}..{hi[i]:+.2f}. "
                        "Is it commissioned and powered? Check it on the robot.")
        return None

    def hands_free(now: float) -> None:
        health = source.health(now)
        live = health["left"] == health["right"] == "live"
        if not live:
            gesture["live_since"], gesture["armed"] = None, True   # hands gone: next appearance starts
        if ctl.state == State.ENGAGED and not gesture["measured"]:
            pose, _ = source.operator_pose()
            stretch = gesture["stretch"]
            wrists = np.array([source._latest[side][:3, 3] for side in ("left", "right")])
            if pose is None or (stretch is not None and np.max(np.linalg.norm(wrists - stretch[1], axis=1)) > STRETCH_STILL_M):
                gesture["stretch"] = None
            elif stretch is None:
                gesture["stretch"] = (now, wrists)
            elif now - stretch[0] >= STRETCH_HOLD_S:
                calibrate(pose, measured=True)
                gesture["measured"] = True
        if ctl.state in (State.ENGAGING, State.ENGAGED, State.FROZEN) and source.pinch_fired(now):
            log("pinch on both hands: stopping, arms go home")
            gesture["armed"] = False   # restart: hands out of view, then back
            source.press_toggle()
            return
        if ctl.state != State.HOLD:
            return
        if getattr(sink, "paused", False):
            gesture["live_since"] = None   # WALK_DECOUPLED: the robot refuses arm targets
            return
        bad = joints_out_of_range()
        if bad:
            gesture["live_since"] = None
            if bad != gesture.get("bad"):
                log(f"not starting: {bad}")
            gesture["bad"] = bad
            return
        gesture["bad"] = None
        if (not live or not gesture["armed"] or source.start_blocker(now) is not None
                or (feed is not None and feed.age() > VIDEO_LOST_S)):
            gesture["live_since"] = None
            return
        if gesture["live_since"] is None:
            gesture["live_since"] = now
        elif now - gesture["live_since"] >= AUTO_START_AFTER_S:
            gesture["live_since"] = None
            pose, _ = source.operator_pose()
            measured_now = pose is not None
            gesture["measured"] = measured_now or gesture["measured"]
            if pose is None:
                pose = estimate(source._latest["head"], gesture["pose"])
            gesture["pose"] = pose
            log("hands tracked: starting")
            calibrate(pose, measured=measured_now)
            source.press_toggle()

    def on_sigterm(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_sigterm)
    keyboard = Keyboard(on_key)
    exit_code = 0
    try:
        if feed is not None:
            feed.start()
        keyboard.start()
        ip = interface_ip(args.interface)
        log(f"face the robot's forward, then on the Vision Pro open  {headset_url(ip, int(tv.vuer.port))}")
        log(f"domain {args.domain_id} on {args.interface or 'default interface'}, arms={','.join(arms)}, "
            f"vel-scale={args.vel_scale}, map={args.map}, waist={'on' if args.waist else 'held'}, "
            f"left wrist={'held' if args.hold_left_wrist else 'on'}, head={'held' if args.no_head else 'follows (' + args.head_axes + ' axes)'}")
        log("waiting for WALK_TELEOP (pad: LB+B, then LB + D-pad right). Ctrl-C to quit")
        waiting = threading.Event()
        authority_blocked = threading.Event()
        take_authority = sink.robot.acquire_authority

        def acquire_when_free(client_name: str):
            """Another program holding the robot is waited out, not a crash."""
            while True:
                try:
                    return take_authority(client_name)
                except Exception as e:  # merai._core.ServiceCallError
                    if "held by another client" not in str(e):
                        raise
                    if not authority_blocked.is_set():
                        log("another program holds the robot's command authority: waiting for it "
                            "to stop (Ctrl-C to quit)")
                        authority_blocked.set()
                    time.sleep(1.0)

        sink.robot.acquire_authority = acquire_when_free
        if True:
            def show_waiting() -> None:
                kinematics.update(cfg.ready_pose)
                positions, quats = kinematics.poses()
                while not waiting.is_set():
                    now = time.monotonic()
                    source.read(now)
                    if authority_blocked.is_set():
                        tv.set_status(["REAL ROBOT: BUSY", "Another program is controlling the robot",
                                       "Waiting for it to stop"])
                    else:
                        tv.set_status(["REAL ROBOT: NOT IN WALK_TELEOP", "On the pad: LB+B, then LB + D-pad right"])
                    if source.in_vr(now):
                        tv.follow_head(source._latest["head"])
                    if robot_view:
                        tv.publish(positions, quats)
                    time.sleep(0.1)
            threading.Thread(target=show_waiting, daemon=True).start()
        try:
            ctl.start(time.monotonic())
        finally:
            waiting.set()
            time.sleep(0.15)
        log("ready. Keys: [r] start/stop  [f] freeze  [q] arms home and quit")
        if walker is not None:
            walker.start()
            turn = ("left foot forward turns right" if args.rudder_turn == "left-foot-right"
                    else "left foot forward turns left")
            log(f"pedals: right toe brake forward, left backward (full = {args.walk_max_vx} m/s), rudder: {turn} "
                f"(full = {args.walk_max_yaw} rad/s), ramp {args.walk_ramp} s. Walks only while the arms follow you "
                f"and the video is live")
        if gestures:
            log("hands-free: follows as soon as both hands are tracked; hands out of view sends the arms home")

        video_freeze = {"active": False, "back": None}
        wrist_log = None
        wrist_cols = {side: [cfg.index(f"{side}_wrist_{j}_joint") for j in ("roll", "pitch", "yaw")]
                      for side in ("right", "left")}
        import mujoco
        from merai_teleop.frames import mat_to_quat
        _m = ctl.ik.model
        elbow_body = {side: mujoco.mj_name2id(_m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_elbow_link") for side in ("right", "left")}
        wrist_model = {side: [int(_m.jnt_qposadr[mujoco.mj_name2id(_m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_wrist_{j}_joint")])
                              for j in ("roll", "pitch", "yaw")] for side in ("right", "left")}
        if args.record_wrists:
            wrist_path = Path.home() / ".cache" / "xr_teleoperate" / time.strftime("wrists-%Y%m%d-%H%M%S.csv")
            wrist_log = open(wrist_path, "w", buffering=1 << 16)
            wrist_log.write("t," + ",".join(f"{side}_{j}_{kind}" for side in ("right", "left")
                                            for j in ("roll", "pitch", "yaw") for kind in ("cmd", "meas"))
                            + ",leash_hits,drift,"
                            + ",".join(f"{side}_{c}" for side in ("right", "left") for c in
                                       ("you_turn", "you_tilt", "you_twist", "robot_turn", "robot_tilt", "robot_twist",
                                        "need_roll", "need_pitch", "need_yaw", "ik_roll", "ik_pitch", "ik_yaw")) + "\n")
            log(f"recording wrists to {wrist_path}")
            if feed is not None and feed.jpeg is not None:
                feed.jpeg.snapshot_dir = wrist_path.with_suffix("")       # wrists-<time>/<monotonic>.jpg
                feed.jpeg.snapshot_dir.mkdir(exist_ok=True)
                log(f"and head-camera frames to {feed.jpeg.snapshot_dir}/")
            elif feed is not None:
                log("(no head-camera frames with --video webrtc: the laptop does not see the video)")
        next_t = time.perf_counter()
        last_status = 0.0
        last_panel = None
        tick = 0
        while not ctl.done:
            now = time.monotonic()
            if quit_requested.is_set():
                break
            if feed is not None and ctl.state in (State.ENGAGING, State.ENGAGED) and feed.age() > VIDEO_LOST_S:
                log("video lost: arms frozen until it is back")
                source.press_freeze()
                video_freeze["active"], video_freeze["back"] = True, None
            if video_freeze["active"]:
                # One camera hiccup must not lock the operator out: resume from where the
                # arms froze once the video has been live for VIDEO_BACK_S.
                if ctl.state != State.FROZEN and not source._freeze.is_set():
                    video_freeze["active"] = False      # stopped or sent home meanwhile
                elif ctl.state == State.FROZEN and feed.age() < 0.3:
                    video_freeze["back"] = video_freeze["back"] or now
                    if now - video_freeze["back"] >= VIDEO_BACK_S:
                        log("video back: following again")
                        ctl._reset_ik_to(ctl.filter.q)
                        ctl._enter(State.ENGAGING, now)
                        video_freeze["active"] = False
                else:
                    video_freeze["back"] = None
            if feed is not None:
                feed.poll()
            info = ctl.tick(now, source.read(now))
            if walker is not None:
                if ctl.state != State.ENGAGED:
                    walker.allow(False, "arms not following")
                elif getattr(sink, "paused", False):
                    walker.allow(False, "not in WALK_TELEOP")
                elif feed is not None and feed.age() > VIDEO_LOST_S:
                    walker.allow(False, "video lost")
                elif not source.in_vr(now):
                    walker.allow(False, "headset not in VR")
                else:
                    walker.allow(True)
            if wrist_log is not None and ctl.state == State.ENGAGED:
                # t, per side: commanded and measured roll/pitch/yaw, then leash hits and drift freeze.
                row = [f"{now:.3f}"]
                for side in ("right", "left"):
                    for j in wrist_cols[side]:
                        row.append(f"{info.q[j]:.4f}")
                        row.append("" if info.q_meas is None else f"{info.q_meas[j]:.4f}")
                row += [str(ctl.filter.dev_limited), "1" if ctl.t_drift is not None else "0"]
                # Your hand as the robot should copy it (the IK's own goal, rate limits aside) vs the
                # robot's hand. Robot axes: x forward, y left, z up. turn = atan2(left, forward) of the
                # fingers, tilt = their up angle, twist = the thumb axis about the fingers. Then the
                # wrist angles your hand needs on the robot's current forearm vs the wrist it has.
                for side in ("right", "left"):
                    clutch = ctl.clutch[side]
                    if getattr(clutch, "_reference", None) is None:
                        row += [""] * 12
                        continue
                    want = (clutch.operator_frame.rot(mat_to_quat(source._latest[side][:3, :3]))
                            @ clutch.operator_frame.rot(clutch._reference).T)
                    got = ctl.ik.hand_pose(side).rotation().as_matrix()
                    for R in (want, got):
                        f, up = R[:, 0], R[:, 2]
                        side_axis = np.cross(np.array([0.0, 0.0, 1.0]), f)
                        twist = np.arctan2(-(up @ side_axis), up @ np.cross(f, side_axis)) if np.linalg.norm(side_axis) > 1e-6 else 0.0
                        row += [f"{np.degrees(np.arctan2(f[1], f[0])):.1f}",
                                f"{np.degrees(np.arctan2(f[2], np.hypot(f[0], f[1]))):.1f}", f"{np.degrees(twist):.1f}"]
                    elbow = ctl.ik.configuration.data.xmat[elbow_body[side]].reshape(3, 3)
                    W = elbow.T @ want                                  # = Rx(roll) Ry(pitch) Rz(yaw) on the robot's wrist
                    row += [f"{np.arctan2(-W[1, 2], W[2, 2]):.3f}", f"{np.arcsin(np.clip(W[0, 2], -1, 1)):.3f}",
                            f"{np.arctan2(-W[0, 1], W[0, 0]):.3f}"]
                    row += [f"{v:.3f}" for v in ctl.ik.q[wrist_model[side]]]
                wrist_log.write(",".join(row) + "\n")
            drain_notes(ctl)
            if gestures and tick % 5 == 0:
                hands_free(now)
            if tick % 3 == 0:
                # Measured joints where the robot reports them, else the commanded ones.
                q = np.array(cfg.ready_pose if info.q is None else info.q, dtype=float)
                if info.q_meas is not None:
                    # A reading far outside the joint's limits is a bad sensor value (the
                    # left wrist roll reads +3.2 rad while straight): draw the command.
                    sane = (np.isfinite(info.q_meas) & (info.q_meas >= lo - OUT_OF_RANGE_RAD)
                            & (info.q_meas <= hi + OUT_OF_RANGE_RAD))
                    q = np.where(sane, info.q_meas, q)
                q = np.where(np.isfinite(q), q, cfg.ready_pose)
                if use_video and head is not None:
                    # Immersive video points where the robot's head points (measured, not commanded).
                    if head.forward is None or info.q_meas is None:
                        tv.set_camera_aim(None)
                    else:
                        got = head.measured(info.q_meas)
                        tv.set_camera_aim(head.forward, got[HEAD_YAW], got[HEAD_PITCH])
                if robot_view:
                    kinematics.set_fingers({k: v for side in arms for k, v in
                                            urdf_angles(side, fingers.closed[side]).items()})
                    kinematics.update(q)
                    tv.publish(*kinematics.poses())
                if tick % 15 == 0:
                    panel = headset_lines(ctl, source, now, gestures, gesture, walker)
                    if panel != last_panel:
                        last_panel = panel
                        log("headset shows: " + " | ".join(panel))
                    tv.set_status(panel)
                    if ctl.state == State.HOLD and source.in_vr(now):
                        tv.follow_head(source._latest["head"])
            tick += 1
            if (hands is not None or robot_view) and ctl.state == State.ENGAGED:
                # Fingers follow only while the arms do; otherwise the hands keep their grip.
                for side in arms:
                    fingers.update(side, source.finger_joints(side, now), now)
                if hands is not None:
                    hands.update(fingers.closed, now)
            if now - last_status > 1.0:
                last_status = now
                video = "off" if feed is None else f"{feed.age():.2f}s"
                grip = "" if hands is None else "  grip " + " ".join(
                    f"{side[0].upper()}{100 * sum(fingers.closed[side].values()) / 6:3.0f}%" for side in arms)
                look = rolls = ""
                if ctl.state == State.ENGAGED:
                    # Wrist roll at each stage: yours, the IK target, the command, the robot.
                    for side in arms:
                        try:
                            rolls += "  " + side[0].upper() + " roll " + wrist_roll_report(side, info)
                        except Exception as e:   # a diagnostic must never stop teleop
                            rolls += f"  {side[0].upper()} roll ?({e.__class__.__name__})"
                if head is not None:
                    # Commanded vs measured (yaw +left, pitch +down): shows whether the robot takes head targets.
                    want = head.command
                    you = head.operator
                    look = "  head you " + ("--" if you is None else f"{you[HEAD_YAW]:+.2f}/{you[HEAD_PITCH]:+.2f}")
                    look += f" cmd {want[HEAD_YAW]:+.2f}/{want[HEAD_PITCH]:+.2f}"
                    if info.q_meas is not None:
                        got = head.measured(info.q_meas)
                        look += f" meas {got[HEAD_YAW]:+.2f}/{got[HEAD_PITCH]:+.2f}"
                walking = "" if walker is None else "  " + walker.report()
                log(f"{info.state.value:11s} hands {'ok' if info.pico_ok else '--'}  video age {video}{walking}{grip}{look}{rolls}")
            next_t += ctl.dt
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.1:
                next_t = time.perf_counter()
        stop_walking()
        if ctl.started and not ctl.done:
            run_shutdown(ctl)
            drain_notes(ctl)
    except KeyboardInterrupt:
        log("interrupted: sending the arms home")
        try:
            stop_walking()
            if ctl.started:
                run_shutdown(ctl)
        except (KeyboardInterrupt, Abort, SinkAbort) as e:
            log(f"shutdown cut short: {e!r}")
    except (Abort, SinkAbort) as e:
        log(f"ABORT: {e}. The policy brings the arms home")
        exit_code = 1
    finally:
        keyboard.stop()
        try:
            stop_walking()
        except Exception as e:
            log(f"could not stop walking cleanly: {e}")
        try:
            sink.end()
        except Exception as e:
            log(f"could not release the robot cleanly: {e}")
        if feed is not None:
            feed.stop()
        if hands is not None:
            hands.close()
        if voice is not None:
            voice.close()
        if converter is not None:
            converter.close()
        tv.close()
    log("stopped")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
