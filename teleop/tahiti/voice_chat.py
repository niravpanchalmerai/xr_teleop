"""Talk to the robot: Gemini Live through the robot's mic and speaker.

    person --> robot mic (echo-cancelled, 16 kHz) --> Gemini Live --> robot speaker (24 kHz)
                     \\--> this laptop's speakers (what the person says)
    head camera, about 1 frame a second --> Gemini (it can see)
    both transcripts --> subtitles in the headset (VoiceChat, used by teleop_tahiti.py --gemini)

Standalone (prints the conversation; Ctrl-C stops):
    GEMINI_API_KEY=... .venv-tahiti/bin/python teleop/tahiti/voice_chat.py              # robot mic + speaker
    GEMINI_API_KEY=... .venv-tahiti/bin/python teleop/tahiti/voice_chat.py --audio local --no-vision
                                                    # this laptop's mic + speakers (use headphones)

The robot's mic is the ReSpeaker's processed channel, echo-cancelled against its own
speaker, so Gemini does not hear itself and people can talk over it (barge-in).
The laptop's mic has no echo cancellation: with --audio local, wear headphones.

Teleop runs this file as a child process (--json): a slow network or a crash here can
never touch the arm loop. Child -> parent: one JSON object per line on stdout
({"user": text}, {"gemini": text}, {"turn": "done"|"interrupted"}, {"state": text}).
Parent -> child: {"jpeg": base64} lines on stdin; EOF on stdin stops the child.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MIC_RATE = 16000                 # Gemini's input, and the robot mic's own rate
GEMINI_RATE = 24000              # Gemini's audio output
MIC_CHUNK_S = 0.1
PLAY_SLICE_S = 0.25              # robot playback slices: a barge-in cuts within one slice
VISION_PERIOD_S = 1.0            # Gemini takes at most about 1 frame a second
VISION_MAX_AGE_S = 2.0
MONITOR_MAX_S = 0.5              # laptop speakers: drop audio rather than fall behind
MONITOR_PREBUFFER_S = 0.15       # ... and wait for this much after running dry (Wi-Fi jitter)
SUBTITLE_HOLD_S = 6.0            # subtitles clear this long after the last word
SUBTITLE_MAX_CHARS = 280         # the headset shows the newest two lines of each anyway
RESTART_S = 5.0
LOG_PATH = Path.home() / ".cache" / "xr_teleoperate" / "voice-chat.log"

# The model the gemini-live-api-examples repo uses. --model overrides it.
DEFAULT_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.8-live")
DEFAULT_VOICE = "Puck"
DEFAULT_PROMPT = (
    "You are Tahiti, a friendly humanoid robot made by merai. People talk to you in person: you "
    "hear them through the microphone in your head and answer through your speaker. You also see "
    "through your head camera, about one picture a second. Speak naturally and keep answers short, "
    "one or two sentences, unless someone asks for more. Your body is being driven remotely by an "
    "operator; you do not control your arms or legs, so never promise to move or pick things up."
)


# =================================================================================
# Child process: audio + Gemini Live
# =================================================================================

def gemini_client():
    """google-genai >= 3 defaults to API v1, where the Live API does not exist (every model:
    HTTP 404, and no model lists bidiGenerateContent). Live is on v1beta, as in the examples."""
    from google import genai
    from google.genai import types

    return genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                        http_options=types.HttpOptions(api_version=os.environ.get("GEMINI_API_VERSION", "v1beta")))


class Output:
    """Events for the parent (JSON lines) or for a person reading the terminal."""

    def __init__(self, as_json: bool) -> None:
        self.as_json = as_json
        self.lock = threading.Lock()
        self._last_state = None

    def emit(self, **event) -> None:
        with self.lock:
            if self.as_json:
                sys.stdout.write(json.dumps(event) + "\n")
                sys.stdout.flush()
            elif "state" in event:
                if event["state"] != self._last_state:
                    print(f"[voice] {event['state']}", flush=True)
            elif "line" in event:
                print(event["line"], flush=True)
            if "state" in event:
                self._last_state = event["state"]

    def state(self, text: str) -> None:
        if text != self._last_state:
            self.emit(state=text)


class Player:
    """int16 mono to a sounddevice output. write() appends, clear() drops what is queued.
    max_s drops the oldest audio past that much (a live monitor must not fall behind);
    prebuffer_s waits for that much after running dry, so network jitter is not heard."""

    def __init__(self, rate: int, max_s: float | None = None, prebuffer_s: float = 0.0) -> None:
        import sounddevice as sd

        self.buf = bytearray()
        self.lock = threading.Lock()
        self.max_bytes = int(max_s * rate) * 2 if max_s else None
        self.prebuffer = int(prebuffer_s * rate) * 2
        self.primed = self.prebuffer == 0
        self.stream = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16",
                                         callback=self._callback, latency="low")
        self.stream.start()

    def _callback(self, out, frames, time_info, status) -> None:
        n = len(out)
        with self.lock:
            if not self.primed and len(self.buf) >= self.prebuffer:
                self.primed = True
            k = min(n, len(self.buf)) if self.primed else 0
            out[:k] = bytes(self.buf[:k])
            del self.buf[:k]
            if self.primed and not self.buf and self.prebuffer:
                self.primed = False
        if k < n:
            out[k:] = b"\0" * (n - k)

    def write(self, pcm: bytes) -> None:
        with self.lock:
            self.buf += pcm
            if self.max_bytes and len(self.buf) > self.max_bytes:
                excess = len(self.buf) - self.max_bytes
                del self.buf[:excess - excess % 2]

    def clear(self) -> None:
        with self.lock:
            self.buf.clear()

    def close(self) -> None:
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


class RobotAudio:
    """The robot's mic and speaker (merai_manip.Audio, over the robot's DDS).
    Two clients: the mic is read in one thread while the speaker streams in another."""

    def __init__(self, interface: str | None, domain_id: int | None) -> None:
        sys.path.insert(0, str(REPO_ROOT))
        from teleop.tahiti.robot import add_sdk_to_path

        add_sdk_to_path()
        from merai_manip import Audio

        self.mic = Audio(interface, domain_id=domain_id, mic=True)
        self.speaker = Audio(interface, domain_id=domain_id, mic=False)
        state = self.mic.state()
        if not state.get("mic_ok", True) or not state.get("mic_enabled", True):
            raise RuntimeError("the robot's mic is off or failed (tools/services.py mic on)")
        if not state.get("speaker_enabled", True):
            raise RuntimeError("the robot's speaker is switched off (tools/services.py speaker on)")

    def chunks(self):
        yield from (a.tobytes() for a in self.mic.listen(MIC_CHUNK_S))

    def play(self, pcm: bytes, rate: int) -> None:
        import numpy as np

        # Paced to real time on the robot side, with a little lead: returns about as fast as it plays.
        self.speaker.play(np.frombuffer(pcm, dtype="<i2"), rate, interrupt=False, wait=False)

    def stop(self) -> None:
        self.speaker.stop()

    def close(self) -> None:
        try:
            self.speaker.stop()
        except Exception:
            pass
        self.mic.close()
        self.speaker.close()


class LocalAudio:
    """This laptop's default mic and speakers. No echo cancellation: use headphones."""

    def __init__(self) -> None:
        import sounddevice as sd

        self.mic_q: queue.Queue[bytes] = queue.Queue(maxsize=100)

        def on_mic(data, frames, time_info, status) -> None:
            try:
                self.mic_q.put_nowait(bytes(data))
            except queue.Full:
                pass

        self.input = sd.RawInputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                                       blocksize=int(MIC_RATE * MIC_CHUNK_S), callback=on_mic)
        self.input.start()
        self.out = Player(GEMINI_RATE)

    def chunks(self):
        while True:
            try:
                yield self.mic_q.get(timeout=2.0)
            except queue.Empty:
                raise TimeoutError("laptop mic: no audio for 2 s") from None

    def play(self, pcm: bytes, rate: int) -> None:
        if rate != GEMINI_RATE:
            raise ValueError(f"unexpected Gemini audio rate {rate}")
        self.out.write(pcm)

    def stop(self) -> None:
        self.out.clear()

    def close(self) -> None:
        self.input.stop()
        self.input.close()
        self.out.close()


class Speaker(threading.Thread):
    """Plays Gemini's audio on the backend in short slices; clear() (barge-in) drops the rest."""

    def __init__(self, audio, out: Output) -> None:
        super().__init__(daemon=True, name="speaker")
        self.audio, self.out = audio, out
        self.q: queue.Queue = queue.Queue()
        self.generation = 0
        self.slice_bytes = int(PLAY_SLICE_S * GEMINI_RATE) * 2

    def write(self, pcm: bytes, rate: int) -> None:
        self.q.put((self.generation, pcm, rate))

    def clear(self) -> None:
        self.generation += 1
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        self.q.put(("stop", None, None))

    def close(self) -> None:
        self.q.put((None, None, None))

    def run(self) -> None:
        while True:
            gen, pcm, rate = self.q.get()
            if gen is None:
                return
            try:
                if gen == "stop":
                    self.audio.stop()
                    continue
                if gen != self.generation:
                    continue
                parts, size = [pcm], len(pcm)
                while size < self.slice_bytes:
                    try:
                        g, more, r = self.q.get_nowait()
                    except queue.Empty:
                        break
                    if g in (None, "stop") or r != rate:
                        self.q.put((g, more, r))   # keep it; play what we have first
                        break
                    if g == self.generation:
                        parts.append(more)
                        size += len(more)
                if gen == self.generation:
                    self.audio.play(b"".join(parts), rate)
            except Exception as e:   # one failed slice must not end the conversation
                self.out.state(f"speaker error: {e}")


class Turns:
    """Builds whole utterances from Gemini's transcript fragments."""

    def __init__(self, out: Output) -> None:
        self.out = out
        self.user = self.gemini = ""
        self.user_open = self.gemini_open = False

    def heard(self, text: str) -> None:
        if not self.user_open:
            self.user, self.user_open = "", True
        self.user += text
        if self.out.as_json:
            self.out.emit(user=self.user.strip())

    def said(self, text: str = "") -> None:
        if not self.gemini_open:
            # Gemini starts a new reply: the person's utterance is complete.
            if self.user_open and not self.out.as_json and self.user.strip():
                self.out.emit(line=f"  you: {self.user.strip()}")
            self.gemini, self.gemini_open, self.user_open = "", True, False
            self.out.state("speaking")
        if text:
            self.gemini += text
            if self.out.as_json:
                self.out.emit(gemini=self.gemini.strip())

    def end(self, how: str) -> None:
        if self.gemini_open and not self.out.as_json and self.gemini.strip():
            self.out.emit(line=f"robot: {self.gemini.strip()}" + (" [interrupted]" if how == "interrupted" else ""))
        self.gemini_open = False
        if self.out.as_json:
            self.out.emit(turn=how)
        self.out.state("listening")


class _GoAway(Exception):
    pass


class Chat:
    def __init__(self, args, out: Output) -> None:
        self.args, self.out = args, out
        self.audio = None
        self.speaker: Speaker | None = None
        self.monitor: Player | None = None
        self.frame: tuple[bytes, float] | None = None     # newest JPEG and when it arrived
        self.handle: str | None = None                    # session resumption
        self.loop: asyncio.AbstractEventLoop | None = None
        self.mic_q: asyncio.Queue | None = None
        self.stop = threading.Event()
        self.stop_async: asyncio.Event | None = None    # mirrors self.stop inside the loop

    # --- audio and frames, in threads --------------------------------------------
    def open_audio(self) -> None:
        while not self.stop.is_set():
            try:
                self.audio = RobotAudio(self.args.interface, self.args.domain_id) if self.args.audio == "robot" \
                    else LocalAudio()
                break
            except Exception as e:
                self.out.state(f"error: {self.args.audio} audio: {e}")
                self.stop.wait(RESTART_S)
        if self.audio is None:
            return
        if self.args.monitor:
            try:
                self.monitor = Player(MIC_RATE, max_s=MONITOR_MAX_S, prebuffer_s=MONITOR_PREBUFFER_S)
            except Exception as e:
                self.out.state(f"laptop speakers unavailable: {e}")
        self.speaker = Speaker(self.audio, self.out)
        self.speaker.start()

    def mic_thread(self) -> None:
        while not self.stop.is_set():
            try:
                for pcm in self.audio.chunks():
                    if self.stop.is_set():
                        return
                    if self.monitor is not None:
                        self.monitor.write(pcm)
                    self.loop.call_soon_threadsafe(self._queue_mic, pcm)
            except Exception as e:
                if self.stop.is_set():
                    return
                self.out.state(f"error: mic: {e}")
                self.stop.wait(1.0)

    def _queue_mic(self, pcm: bytes) -> None:
        if self.mic_q.full():
            self.mic_q.get_nowait()       # not connected: keep only the last few seconds
        self.mic_q.put_nowait(pcm)

    def stdin_thread(self) -> None:
        """Frames from the parent; EOF means the parent is gone or done."""
        for line in sys.stdin:
            try:
                msg = json.loads(line)
                if "jpeg" in msg:
                    self.frame = (base64.b64decode(msg["jpeg"]), time.monotonic())
            except (ValueError, TypeError):
                continue
        self.request_stop()

    def request_stop(self) -> None:
        self.stop.set()
        if self.loop is not None and self.stop_async is not None:
            try:
                self.loop.call_soon_threadsafe(self.stop_async.set)
            except RuntimeError:
                pass    # the loop has already finished

    def camera_thread(self) -> None:
        """Standalone: frames straight from the robot camera (merai_manip.Camera, full-rate JPEG
        over ZMQ: more Wi-Fi than teleop's way, where the headset sends one frame a second)."""
        try:
            import cv2

            sys.path.insert(0, str(REPO_ROOT))
            from teleop.tahiti.robot import add_sdk_to_path

            add_sdk_to_path()
            from merai_manip import Camera

            with Camera(depth=False) as cam:
                while not self.stop.is_set():
                    rgb = cam.color(timeout=3.0)
                    h, w = rgb.shape[:2]
                    if w > 640:
                        rgb = cv2.resize(rgb, (640, int(h * 640 / w)))
                    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                            [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        self.frame = (jpeg.tobytes(), time.monotonic())
                    self.stop.wait(VISION_PERIOD_S)
        except Exception as e:
            self.out.state(f"camera unavailable, Gemini cannot see: {e}")

    # --- Gemini ---------------------------------------------------------------------
    def config(self):
        from google.genai import types

        cfg = dict(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.args.voice))),
            system_instruction=types.Content(parts=[types.Part(text=self.args.prompt)]),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            # Without it, audio + video sessions end after about 2 minutes.
            context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
            session_resumption=types.SessionResumptionConfig(handle=self.handle),
        )
        if self.args.vision:
            cfg["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_LOW
        return types.LiveConnectConfig(**cfg)

    async def send_audio(self, session) -> None:
        from google.genai import types

        while True:
            pcm = await self.mic_q.get()
            await session.send_realtime_input(audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={MIC_RATE}"))

    async def send_video(self, session) -> None:
        from google.genai import types

        sent = None
        while True:
            await asyncio.sleep(VISION_PERIOD_S)
            frame = self.frame
            if frame is None or frame is sent or time.monotonic() - frame[1] > VISION_MAX_AGE_S:
                continue
            sent = frame
            await session.send_realtime_input(video=types.Blob(data=frame[0], mime_type="image/jpeg"))

    async def receive(self, session) -> None:
        turns = Turns(self.out)
        while True:
            async for msg in session.receive():
                if msg.session_resumption_update is not None:
                    update = msg.session_resumption_update
                    if update.resumable and update.new_handle:
                        self.handle = update.new_handle
                if msg.go_away is not None:
                    raise _GoAway(msg.go_away.time_left)
                sc = msg.server_content
                if sc is None:
                    continue
                if sc.interrupted:
                    self.speaker.clear()
                    turns.end("interrupted")
                if sc.input_transcription is not None and sc.input_transcription.text:
                    turns.heard(sc.input_transcription.text)
                if sc.model_turn is not None:
                    for part in sc.model_turn.parts or []:
                        blob = part.inline_data
                        if blob is not None and blob.data and (blob.mime_type or "").startswith("audio/pcm"):
                            rate = GEMINI_RATE
                            if "rate=" in blob.mime_type:
                                rate = int(blob.mime_type.split("rate=")[1].split(";")[0])
                            turns.said()
                            self.speaker.write(blob.data, rate)
                if sc.output_transcription is not None and sc.output_transcription.text:
                    turns.said(sc.output_transcription.text)
                if sc.turn_complete:
                    turns.end("done")

    async def session_once(self, client) -> None:
        async with client.aio.live.connect(model=self.args.model, config=self.config()) as session:
            while not self.mic_q.empty():       # audio from while we were not connected is stale
                self.mic_q.get_nowait()
            self.out.state("listening")
            tasks = [asyncio.create_task(self.send_audio(session)), asyncio.create_task(self.receive(session))]
            if self.args.vision:
                tasks.append(asyncio.create_task(self.send_video(session)))
            stopper = asyncio.create_task(self.stop_async.wait())
            try:
                done, _ = await asyncio.wait(tasks + [stopper], return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in tasks + [stopper]:
                    t.cancel()
            for t in done:
                if t is not stopper and t.exception() is not None:
                    raise t.exception()

    def explain_404(self, client) -> str:
        """The Live endpoint answers 404 both for an unknown model and for a bad key: ask which."""
        if getattr(self, "_live_models", None) is None:
            try:
                live, total = [], 0
                for m in client.models.list():
                    total += 1
                    name = (m.name or "").removeprefix("models/")
                    actions = m.supported_actions or []
                    if "bidiGenerateContent" in actions or "live" in name or "native-audio" in name:
                        live.append(f"{name} [{'/'.join(actions) or 'no actions listed'}]")
                self._live_models = sorted(live)
                self._model_count = total
            except Exception as e:
                return f"HTTP 404, and listing models failed too, so the API key is probably wrong: {str(e)[:120]}"
        if any(entry.startswith(self.args.model + " ") for entry in self._live_models):
            return f"HTTP 404 although {self.args.model} is listed for this key"
        return (f"model {self.args.model} not available for this key (HTTP 404). Of {self._model_count} models, "
                "Live candidates: " + (", ".join(self._live_models) or "none") + ". Pass one with --model")

    async def run(self) -> None:
        self.stop_async = asyncio.Event()
        self.loop = asyncio.get_running_loop()
        if self.stop.is_set():
            return
        self.mic_q = asyncio.Queue(maxsize=int(1.0 / MIC_CHUNK_S))
        threading.Thread(target=self.mic_thread, daemon=True, name="mic").start()
        client = gemini_client()
        backoff = 1.0
        while not self.stop.is_set():
            connected_at = time.monotonic()
            try:
                await self.session_once(client)
            except _GoAway:
                self.out.state("reconnecting (the server is closing the session)")
                continue
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self.stop.is_set():
                    break
                if time.monotonic() - connected_at < 3.0:
                    self.handle = None        # maybe the resumption handle is no good: start fresh
                text = str(e).splitlines()[0][:160] if str(e) else e.__class__.__name__
                if "HTTP 404" in text:
                    text = await asyncio.to_thread(self.explain_404, client)
                self.out.state(f"reconnecting in {backoff:.0f} s: {text}")
                self.speaker.clear()
                try:
                    await asyncio.wait_for(self.stop_async.wait(), backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 10.0)
                continue
            backoff = 1.0

    def close(self) -> None:
        self.stop.set()
        if self.speaker is not None:
            self.speaker.clear()
            self.speaker.close()
            self.speaker.join(timeout=2.0)
        if self.monitor is not None:
            self.monitor.close()
        if self.audio is not None:
            self.audio.close()


KNOWN_LIVE_MODELS = (
    "gemini-3.8-live", "gemini-3.1-flash-live-preview", "gemini-2.5-flash-native-audio-latest",
    "gemini-2.5-flash-native-audio-preview-12-2025", "gemini-2.5-flash-native-audio-preview-09-2025",
    "gemini-live-2.5-flash-preview", "gemini-live-2.5-flash", "gemini-2.0-flash-live-001",
)


def probe() -> int:
    """Which models this key lists, and which Live models actually accept a session."""
    from google.genai import types

    client = gemini_client()
    listed = []
    print("models this key lists:")
    for m in client.models.list():
        name = (m.name or "").removeprefix("models/")
        listed.append(name)
        print(f"  {name:55s} {'/'.join(m.supported_actions or [])}")
    candidates = list(dict.fromkeys(list(KNOWN_LIVE_MODELS) + [n for n in listed if "live" in n or "audio" in n]))

    async def try_one(model: str) -> str:
        cfg = types.LiveConnectConfig(response_modalities=[types.Modality.AUDIO])
        try:
            async with asyncio.timeout(15):
                async with client.aio.live.connect(model=model, config=cfg):
                    return "OK"
        except Exception as e:
            return (str(e).splitlines() or [e.__class__.__name__])[0][:110]

    print("\nLive sessions:")
    working = []
    for model in candidates:
        result = asyncio.run(try_one(model))
        print(f"  {model:50s} {result}", flush=True)
        if result == "OK":
            working.append(model)
    print("\nuse: --model " + working[0] if working else "\nno Live model accepted a session with this key")
    return 0 if working else 1


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gemini Live voice chat through the robot's mic and speaker")
    p.add_argument("--audio", choices=["robot", "local"], default="robot",
                   help="robot: the robot's mic and speaker (default). local: this laptop's (use headphones)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini Live model (default {DEFAULT_MODEL})")
    p.add_argument("--voice", default=DEFAULT_VOICE, help=f"Gemini voice (default {DEFAULT_VOICE})")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="system instruction (the robot's persona)")
    p.add_argument("--no-vision", dest="vision", action="store_false", help="Gemini does not see the camera")
    p.add_argument("--no-monitor", dest="monitor", action="store_false",
                   help="do not play the robot mic on this laptop's speakers")
    p.add_argument("--probe", action="store_true",
                   help="list this key's models and try a Live session on each known Live model, then exit")
    p.add_argument("--json", action="store_true", help=argparse.SUPPRESS)   # child of teleop
    p.add_argument("--interface", default=None, help="DDS network interface (default $MERAI_INTERFACE)")
    p.add_argument("--domain-id", type=int, default=None, help="DDS domain (default $MERAI_DOMAIN_ID)")
    args = p.parse_args(argv)
    if args.audio == "local":
        args.monitor = False     # the laptop mic on the laptop speakers would only feed back
    if not os.environ.get("GEMINI_API_KEY"):
        p.error("set GEMINI_API_KEY (https://aistudio.google.com/apikey)")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.probe:
        return probe()
    out = Output(args.json)
    chat = Chat(args, out)
    if args.json:
        threading.Thread(target=chat.stdin_thread, daemon=True, name="stdin").start()
    elif args.vision and args.audio == "robot":
        threading.Thread(target=chat.camera_thread, daemon=True, name="camera").start()
    elif args.vision:
        args.vision = False     # standalone on the laptop: no camera to show Gemini
    out.state(f"starting ({args.audio} audio, model {args.model})")
    try:
        chat.open_audio()
        if chat.audio is not None:
            asyncio.run(chat.run())
    except KeyboardInterrupt:
        pass
    finally:
        chat.close()
        out.state("stopped")
    return 0


# =================================================================================
# Parent side: runs the child, turns its transcripts into headset subtitles
# =================================================================================

def _tail(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= SUBTITLE_MAX_CHARS:
        return text
    cut = text[-SUBTITLE_MAX_CHARS:]
    return "…" + cut[cut.find(" ") + 1:] if " " in cut else "…" + cut


class VoiceChat:
    """Runs voice_chat.py next to teleop and shows the conversation in the headset.

    tv: VRRobot (set_subtitle) or None. frame_source: returns the newest camera JPEG (or None);
    called from this class's own thread, once a second, never from the control loop.
    Never raises after construction: problems show as a "Voice chat: ..." line in the headset."""

    def __init__(self, tv, *, audio: str = "robot", interface: str | None = None, domain_id: int | None = None,
                 model: str | None = None, voice: str | None = None, prompt: str | None = None,
                 frame_source=None, monitor: bool = True, log=print) -> None:
        self.tv, self.log, self.frame_source = tv, log, frame_source
        self.cmd = [sys.executable, str(Path(__file__).resolve()), "--json", "--audio", audio]
        if interface:
            self.cmd += ["--interface", interface]
        if domain_id is not None:
            self.cmd += ["--domain-id", str(domain_id)]
        for flag, value in (("--model", model), ("--voice", voice), ("--prompt", prompt)):
            if value:
                self.cmd += [flag, value]
        if frame_source is None:
            self.cmd.append("--no-vision")
        if not monitor:
            self.cmd.append("--no-monitor")
        self.lock = threading.Lock()
        self.user = self.gemini = ""
        self.updated = 0.0
        self.note: str | None = None
        self.proc: subprocess.Popen | None = None
        self.closing = threading.Event()
        self._shown = None
        self._user_after_gemini = False
        if not os.environ.get("GEMINI_API_KEY"):
            self._set_note("no GEMINI_API_KEY on the laptop")
            log("voice chat: GEMINI_API_KEY is not set: no voice chat")
            self._show()
            return
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._start()
        threading.Thread(target=self._housekeeping, daemon=True, name="voice-chat").start()

    def _start(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self._stderr = open(LOG_PATH, "a", buffering=1)
        self._stderr.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(self.cmd[:5])} ...\n")
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
                                     text=True, bufsize=1, env=env, start_new_session=True)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True, name="voice-chat-read").start()
        self.log(f"voice chat: started (log {LOG_PATH})")

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue    # library chatter
            if not isinstance(msg, dict):
                continue
            with self.lock:
                if "user" in msg:
                    if self.gemini and not self._user_after_gemini:
                        self.gemini = ""            # a new exchange: the old reply goes
                    self.user, self._user_after_gemini = str(msg["user"]), True
                    self.updated = time.monotonic()
                elif "gemini" in msg:
                    self.gemini, self._user_after_gemini = str(msg["gemini"]), False
                    self.updated = time.monotonic()
                elif "turn" in msg:
                    self.updated = time.monotonic()
            if "state" in msg:
                state = str(msg["state"])
                self.log(f"voice chat: {state}")
                ok = state in ("listening", "speaking") or state.startswith("starting")
                self._set_note(None if ok else state)
            if "turn" in msg:
                with self.lock:
                    if self.user or self.gemini:
                        self.log(f"voice chat: person: {self.user!r} / robot: {self.gemini!r}"
                                 + (" (interrupted)" if msg["turn"] == "interrupted" else ""))
            self._show()

    def _set_note(self, note: str | None) -> None:
        with self.lock:
            self.note = None if note is None else f"Voice chat: {note}"[:160]

    def _show(self) -> None:
        with self.lock:
            if self.updated and time.monotonic() - self.updated > SUBTITLE_HOLD_S:
                self.user = self.gemini = ""
                self.updated = 0.0
            lines = []
            if self.user:
                lines.append({"who": "person", "text": _tail(self.user)})
            if self.gemini:
                lines.append({"who": "robot", "text": _tail(self.gemini)})
            if self.note:
                lines.append({"who": "note", "text": self.note})
        if lines != self._shown:
            self._shown = lines
            if self.tv is not None:
                self.tv.set_subtitle(lines)

    def _send_frame(self) -> None:
        try:
            jpeg = self.frame_source()
        except Exception:
            return
        if not jpeg or self.proc is None or self.proc.poll() is not None:
            return
        try:
            self.proc.stdin.write(json.dumps({"jpeg": base64.b64encode(jpeg).decode()}) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def _housekeeping(self) -> None:
        next_frame = 0.0
        while not self.closing.wait(0.2):
            now = time.monotonic()
            if self.proc is not None and self.proc.poll() is not None:
                self._set_note(f"stopped (code {self.proc.returncode}), restarting; see {LOG_PATH}")
                self.log(f"voice chat: exited with code {self.proc.returncode}, restarting in {RESTART_S:.0f} s")
                self._show()
                if self.closing.wait(RESTART_S):
                    return
                self._start()
            if self.frame_source is not None and now >= next_frame:
                next_frame = now + VISION_PERIOD_S
                self._send_frame()
            self._show()

    def close(self) -> None:
        self.closing.set()
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.close()      # EOF: the child stops the robot's speaker and exits
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
