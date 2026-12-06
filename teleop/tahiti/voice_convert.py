"""Speak as the robot: your voice, converted live into another voice, out of the robot's speaker.

    your headset mic (48 kHz) --> noise and background-voice removal --> Seed-VC "tiny" (GPU)
        --> 24 kHz --> robot speaker (merai_manip.Audio, over the robot's DDS)

Hands-free: a level gate passes speech and skips silence, so nothing is sent while you are quiet.
Wear a headset: the robot's mic plays on this laptop (voice_chat.py), and an open laptop mic
would pick that up and send the person's own words back out of the robot.

The conversion is voice_clone's real-time engine (realtime.StreamVC). This file runs in
voice_clone's Python environment (torch + CUDA, Python 3.10), never in .venv-tahiti. The robot
SDK needs Python 3.11+, so it streams to the robot's speaker through a helper: this same file
with --play-robot, in teleop's Python. Teleop
(--voice-convert VOICE) starts it as a child process, like voice_chat.py. The robot mic's
echo cancellation keeps the converted voice out of Gemini and out of the laptop speakers.

Standalone (VOICE is a voice_clone preset such as puck or kore, or a 5-25 s WAV of a voice):
    VC="env -u PYTHONPATH ../manipulation/voice_clone/.venv/bin/python"
    $VC teleop/tahiti/voice_convert.py --list                         # voices and microphones
    $VC teleop/tahiti/voice_convert.py --voice puck --out local       # hear yourself (headphones)
    $VC teleop/tahiti/voice_convert.py --voice puck                   # out of the robot's speaker
    $VC teleop/tahiti/voice_convert.py --voice puck --test-file in.wav --out out.wav

Child -> parent: JSON lines ({"state": text}, {"talking": bool}). Parent -> child: {"voice": name}
lines on stdin switch the voice; EOF on stdin stops it.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VOICE_CLONE = Path(os.environ.get("VOICE_CLONE", REPO_ROOT.parent / "manipulation" / "voice_clone")).expanduser()
VC_PYTHON = VOICE_CLONE / ".venv" / "bin" / "python"
OUT_RATE = 24000          # the converter's vocoder makes 22 kHz audio: 24 kHz loses nothing, half of 48 on Wi-Fi
MAX_SPEAKER_QUEUE_S = 1.0  # robot speaker helper: drop the oldest audio past this much
MAX_BACKLOG = 2           # mic blocks waiting for the GPU; older ones are dropped (latency must not grow)
STATS_PERIOD_S = 30.0
# What the real-time ("tiny") converter loads, under voice_clone/seed-vc/checkpoints/
LIVE_MODELS = ("models--Plachta--Seed-VC", "models--funasr--campplus", "models--FunAudioLLM--CosyVoice-300M",
               "hf_cache/models--facebook--wav2vec2-xls-r-300m")
RESTART_S = 5.0
LOG_PATH = Path.home() / ".cache" / "xr_teleoperate" / "voice-convert.log"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from teleop.tahiti.voice_chat import ChildProcess, Output, Player, Subtitles  # noqa: E402  (stdlib only)


# =================================================================================
# Child process: mic -> voice conversion -> robot speaker (voice_clone's Python)
# =================================================================================

def _voice_clone():
    """Import voice_clone's realtime module (it sets the model cache and Seed-VC's path)."""
    if not (VOICE_CLONE / "realtime.py").is_file() or not (VOICE_CLONE / "seed-vc").is_dir():
        raise RuntimeError(f"voice_clone not set up at {VOICE_CLONE} (run its setup.sh, or set VOICE_CLONE)")
    # With every model already downloaded, load them without asking Hugging Face: offline (no
    # internet on the robot's network) its retries took the start from 5 s to 165 s (2026-12-05).
    checkpoints = VOICE_CLONE / "seed-vc" / "checkpoints"
    if all((checkpoints / d).is_dir() for d in LIVE_MODELS):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(VOICE_CLONE))
    import realtime

    return realtime


class RobotSpeaker:
    """The robot's speaker, through a helper process in teleop's Python (.venv-tahiti): merai's
    compiled client needs Python >= 3.11, voice_clone's environment is 3.10. Raw 24 kHz int16
    goes down the helper's stdin (play_robot below); a dead helper is restarted."""

    def __init__(self, python: str, interface: str | None, domain_id: int | None, out: Output) -> None:
        self.cmd = [python, str(Path(__file__).resolve()), "--play-robot"]
        if interface:
            self.cmd += ["--interface", interface]
        if domain_id is not None:
            self.cmd += ["--domain-id", str(domain_id)]
        self.out = out
        self.error: str | None = "connecting"      # shown until the helper reports ready
        self.proc: subprocess.Popen | None = None
        self.next_start = 0.0
        self._start()

    def _start(self) -> None:
        self.next_start = time.monotonic() + RESTART_S
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True, name="robot-speaker").start()

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            try:
                state = json.loads(line).get("state", "")
            except (ValueError, AttributeError):
                continue
            if state.startswith("error"):
                self.error = state.removeprefix("error: ")
            elif state == "ready":
                self.error = None

    def write(self, pcm) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            if time.monotonic() < self.next_start:
                return                          # dropped: there is no speaker to send it to
            if proc is not None:
                self.error = f"helper exited (code {proc.returncode}), restarting"
            self._start()
            proc = self.proc
        try:
            proc.stdin.write(pcm.tobytes())
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            proc.stdin.close()                  # EOF: the helper stops the speaker and exits
            proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()


def play_robot(args) -> int:
    """The helper (teleop's Python): raw 24 kHz int16 on stdin -> the robot's speaker.
    play() blocks while it streams (paced to real time), so stdin is read in its own thread."""
    import numpy as np

    from teleop.tahiti.robot import add_sdk_to_path

    out = Output(True)
    add_sdk_to_path()
    from merai_manip import Audio

    chunks: queue.Queue = queue.Queue()

    def reader() -> None:
        while True:
            data = os.read(sys.stdin.fileno(), 1 << 16)
            if not data:
                break
            chunks.put(data)
        chunks.put(None)

    threading.Thread(target=reader, daemon=True, name="stdin").start()
    audio, retry_at, carry = None, 0.0, b""
    max_bytes = int(MAX_SPEAKER_QUEUE_S * OUT_RATE) * 2
    try:
        while True:
            if audio is None and time.monotonic() >= retry_at:
                try:
                    audio = Audio(args.interface, domain_id=args.domain_id, mic=False)
                    if not audio.state().get("speaker_enabled", True):
                        audio.close()
                        audio = None
                        raise RuntimeError("the robot's speaker is switched off (tools/services.py speaker on)")
                    out.state("ready")
                except Exception as e:
                    retry_at = time.monotonic() + RESTART_S
                    out.state(f"error: {str(e).splitlines()[0][:160] if str(e) else e.__class__.__name__}")
            try:
                data = chunks.get(timeout=RESTART_S)
            except queue.Empty:
                continue
            if data is None:
                return 0
            parts = [carry, data]
            while True:                         # send what has queued up as one piece
                try:
                    more = chunks.get_nowait()
                except queue.Empty:
                    break
                if more is None:
                    chunks.put(None)
                    break
                parts.append(more)
            pcm = b"".join(parts)
            pcm, carry = pcm[:len(pcm) - len(pcm) % 2], pcm[len(pcm) - len(pcm) % 2:]
            if len(pcm) > max_bytes:            # fell behind: the newest words matter
                pcm = pcm[-max_bytes:]
            if audio is None or not pcm:
                continue
            try:
                audio.play(np.frombuffer(pcm, dtype="<i2"), OUT_RATE, interrupt=False, wait=False)
            except Exception as e:              # one lost piece must not end it
                out.state(f"error: {str(e)[:160]}")
    finally:
        if audio is not None:
            try:
                audio.stop()
            except Exception:
                pass
            audio.close()


class LocalSpeaker:
    """This laptop's default output (headphones: you hear yourself, converted)."""

    def __init__(self) -> None:
        self.player = Player(OUT_RATE, max_s=1.0)

    def write(self, pcm) -> None:
        self.player.write(pcm.tobytes())

    def close(self) -> None:
        self.player.close()


class FileSink:
    def __init__(self, path: str) -> None:
        self.path, self.parts = path, []

    def write(self, pcm) -> None:
        self.parts.append(pcm)

    def close(self) -> None:
        import numpy as np
        import soundfile as sf

        sf.write(self.path, np.concatenate(self.parts) if self.parts else np.zeros(0, np.int16), OUT_RATE)


def open_mic(rate: int, block: int, name: str | None, blocks: queue.Queue):
    """The PipeWire source `name` (default: the system's default mic), mono float32 in blocks."""
    if name:
        os.environ["PULSE_SOURCE"] = name
    import sounddevice as sd

    sd._terminate()
    sd._initialize()        # pick up PULSE_SOURCE
    names = [d["name"] for d in sd.query_devices()]
    device = "pulse" if "pulse" in names else ("pipewire" if "pipewire" in names else None)

    def on_audio(data, frames, time_info, status) -> None:
        try:
            blocks.put_nowait(data[:, 0].copy())
        except queue.Full:
            pass

    stream = sd.InputStream(device=device, samplerate=rate, blocksize=block, channels=1, dtype="float32",
                            latency="low", callback=on_audio)
    stream.start()
    return stream


def file_blocks(path: str, rate: int, block: int, blocks: queue.Queue, paced: bool, stop: threading.Event) -> None:
    import librosa
    import numpy as np

    x, _ = librosa.load(path, sr=rate, mono=True)
    x = np.pad(x, (0, (-len(x)) % block + 4 * block)).astype(np.float32)   # + time for the tail to come out
    t0 = time.monotonic()
    for i, start in enumerate(range(0, len(x), block)):
        if stop.is_set():
            return
        if paced:
            time.sleep(max(0.0, t0 + i * block / rate - time.monotonic()))
        blocks.put(x[start:start + block])
    blocks.put(None)


def default_block() -> float:
    """realtime.py's rule: 0.2 s blocks on AC power, 0.3 s on battery (the GPU is power-limited)."""
    on_ac = any(open(f).read().strip() == "1" for f in glob.glob("/sys/class/power_supply/A*/online"))
    return 0.2 if on_ac else 0.3


def run(args, out: Output) -> int:
    import numpy as np
    import soxr
    import torch

    rt = _voice_clone()
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA GPU for torch: live conversion would be far too slow")
    stop = threading.Event()

    def stdin_thread() -> None:
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict) and msg.get("voice"):
                try:
                    rt.resolve_voice(msg["voice"])
                    vc.pending_voice = msg["voice"]
                    nonlocal voice_name
                    voice_name = Path(msg["voice"]).stem
                    out.state(f"voice: {voice_name}")
                except FileNotFoundError as e:
                    out.state(f"error: {e}")
        stop.set()

    voice_name = Path(args.voice).stem
    out.state(f"loading voice {voice_name}")
    rt.resolve_voice(args.voice)        # a bad name fails here, before a slow model load
    vc = rt.StreamVC("tiny", args.voice, block=args.block, steps=args.steps, gate_db=args.gate,
                     denoise=not args.no_denoise, focus_db=None if args.no_focus else args.focus_db)
    rate, block = vc.sr, vc.block_frame
    resample = soxr.ResampleStream(rate, OUT_RATE, 1, dtype="float32")

    if args.out == "robot":
        sink = RobotSpeaker(args.robot_python, args.interface, args.domain_id, out)
    elif args.out == "local":
        sink = LocalSpeaker()
    else:
        sink = FileSink(args.out)

    blocks: queue.Queue = queue.Queue(maxsize=50)
    mic = None
    if args.json:
        threading.Thread(target=stdin_thread, daemon=True, name="stdin").start()
    if args.test_file:
        paced = args.out in ("robot", "local")      # played: in real time, like a mic; to a file: flat out
        threading.Thread(target=file_blocks, args=(args.test_file, rate, block, blocks, paced, stop),
                         daemon=True, name="test-file").start()
    else:
        while mic is None and not stop.is_set():
            try:
                mic = open_mic(rate, block, args.mic, blocks)
            except Exception as e:
                out.state(f"error: microphone: {e}")
                stop.wait(RESTART_S)
    mic_name = "test file" if args.test_file else (args.mic or "default mic")
    ready = lambda: f"ready (voice {voice_name}, {mic_name} -> {args.out})"  # noqa: E731
    out.state(ready())

    talking, dropped, next_stats = False, 0, time.monotonic() + STATS_PERIOD_S
    try:
        while not stop.is_set():
            try:
                x = blocks.get(timeout=1.0)
            except queue.Empty:
                if mic is not None:
                    out.state("error: microphone: no audio for 1 s")
                continue
            if x is None:
                break                                   # end of the test file
            speaker_error = getattr(sink, "error", None)
            if speaker_error == "connecting":
                out.state("connecting to the robot's speaker")
            else:                                       # (printed only when it changes)
                out.state(f"error: robot speaker: {speaker_error}" if speaker_error else ready())
            if mic is not None and blocks.qsize() > MAX_BACKLOG:
                while blocks.qsize() > MAX_BACKLOG:     # the GPU fell behind: catch up
                    blocks.get_nowait()
                    dropped += 1
            y = vc.process(x)
            now_talking = vc.quiet_blocks <= vc.hang_blocks
            if now_talking != talking:
                talking = now_talking
                out.emit(talking=talking)
            y = resample.resample_chunk(y)
            if talking or np.any(y):
                sink.write((np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16))
            if time.monotonic() >= next_stats:
                next_stats = time.monotonic() + STATS_PERIOD_S
                print(f"[voice] {vc.stats()}  dropped blocks={dropped}", file=sys.stderr, flush=True)
    finally:
        stop.set()
        if mic is not None:
            mic.stop()
            mic.close()
        if sink is not None:
            sink.close()
        print(f"[voice] {vc.stats()}  dropped blocks={dropped}", file=sys.stderr, flush=True)
    return 0


def list_devices() -> None:
    rt = _voice_clone()
    print("Voices:", ", ".join(rt.list_voices()), " (or a path to a 5-25 s WAV)")
    print(f"\nMicrophones (--mic)   [default: {rt.pactl('get-default-source')}]")
    for name, desc in rt.pw_devices("sources"):
        if ".monitor" not in name:
            print(f"  {name}\n      {desc}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Your voice, converted live, out of the robot's speaker")
    p.add_argument("--voice", default="puck", help="voice_clone preset (puck, kore, ...) or a 5-25 s WAV")
    p.add_argument("--mic", default=None, help="PipeWire source name (see --list; default: the system's mic)")
    p.add_argument("--out", default="robot",
                   help="robot (default), local (this laptop's speakers/headphones) or a .wav path")
    p.add_argument("--block", type=float, default=None,
                   help="seconds per block (default 0.2 on AC power, 0.3 on battery): less = less delay, more GPU")
    p.add_argument("--steps", type=int, default=10, help="diffusion steps (fewer = faster)")
    p.add_argument("--gate", type=float, default=-45.0, help="silence gate, dBFS (raise it if noise gets through)")
    p.add_argument("--focus-db", type=float, default=12.0,
                   help="mute sound this many dB quieter than your voice (people behind you)")
    p.add_argument("--no-focus", action="store_true", help="keep quieter background voices")
    p.add_argument("--no-denoise", action="store_true", help="no noise or background-voice removal")
    p.add_argument("--test-file", default=None, help="convert this audio file instead of the mic")
    p.add_argument("--list", action="store_true", help="list voices and microphones, then exit")
    p.add_argument("--robot-python", default=str(REPO_ROOT / ".venv-tahiti" / "bin" / "python"),
                   help="teleop's Python, which streams to the robot's speaker (default .venv-tahiti)")
    p.add_argument("--play-robot", action="store_true", help=argparse.SUPPRESS)   # that helper
    p.add_argument("--json", action="store_true", help=argparse.SUPPRESS)   # child of teleop
    p.add_argument("--interface", default=None, help="DDS network interface (default $MERAI_INTERFACE)")
    p.add_argument("--domain-id", type=int, default=None, help="DDS domain (default $MERAI_DOMAIN_ID)")
    args = p.parse_args(argv)
    if args.block is None:
        args.block = default_block()
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.play_robot:
        return play_robot(args)
    if args.list:
        list_devices()
        return 0
    os.environ.setdefault("TQDM_DISABLE", "1")   # before torch imports tqdm: Seed-VC draws a bar per block
    out = Output(args.json)
    try:
        return run(args, out)
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        out.state(f"error: {str(e).splitlines()[0][:200] if str(e) else e.__class__.__name__}")
        raise
    finally:
        out.state("stopped")


# =================================================================================
# Parent side (teleop's Python): runs the child, shows problems in the headset
# =================================================================================

class VoiceConvert:
    """Runs this file in voice_clone's Python next to teleop. subtitles: a Subtitles (shared
    with VoiceChat) or a VRRobot / None. Never raises after construction: problems show as a
    "Your voice: ..." line in the headset."""

    def __init__(self, subtitles, *, voice: str, out: str = "robot", mic: str | None = None,
                 interface: str | None = None, domain_id: int | None = None, log=print) -> None:
        self.sub = subtitles if isinstance(subtitles, Subtitles) else Subtitles(subtitles)
        self.log = log
        self.child: ChildProcess | None = None
        if not VC_PYTHON.is_file():
            self._note(f"voice_clone is not set up ({VOICE_CLONE}/setup.sh)")
            log(f"voice convert: no {VC_PYTHON}: run voice_clone's setup.sh (or set VOICE_CLONE)")
            return
        cmd = [str(VC_PYTHON), str(Path(__file__).resolve()), "--json", "--voice", voice, "--out", out,
               "--robot-python", sys.executable]
        if mic:
            cmd += ["--mic", mic]
        if interface:
            cmd += ["--interface", interface]
        if domain_id is not None:
            cmd += ["--domain-id", str(domain_id)]
        self.child = ChildProcess("voice convert", cmd, LOG_PATH, on_message=self._on_message,
                                  on_exit=self._on_exit, tick=self.sub.show, log=log)

    def _note(self, text: str | None) -> None:
        self.sub.note("convert", None if text is None else f"Your voice: {text}")
        self.sub.show()

    def _on_message(self, msg: dict) -> None:
        if "state" in msg:
            state = str(msg["state"])
            self.log(f"voice convert: {state}")
            if state.startswith("ready") or state.startswith("voice:"):
                self._note(None)
            elif state.startswith("loading"):
                self._note(state + "...")
            elif state != "stopped":
                self._note(state)

    def _on_exit(self, text: str) -> None:
        self._note(text)

    def set_voice(self, voice: str) -> None:
        if self.child is not None:
            self.child.send({"voice": voice})

    def close(self) -> None:
        if self.child is not None:
            self.child.close()


if __name__ == "__main__":
    sys.exit(main())
