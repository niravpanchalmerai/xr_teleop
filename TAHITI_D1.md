# Tahiti D1 teleop with Apple Vision Pro

Your hands drive the robot's arms while its walking policy keeps it balanced. The robot's head camera is shown in the headset.

```
Vision Pro --Wi-Fi--> laptop (TeleVuer + IK) --merai DDS--> robot in WALK_TELEOP
Vision Pro <--------- laptop <--- head camera (TCP 7480) <--- robot
```

The program never changes the robot's mode. Keep the gamepad with a second person, who can take the robot out of `WALK_TELEOP` at any time.

## Setup (once)

```bash
cd ~/Documents/xr_teleoperate
git submodule update --init --depth 1 teleop/televuer
uv venv --python 3.12 .venv-tahiti
uv pip install --python .venv-tahiti/bin/python -r requirements_tahiti.txt
uv pip install --python .venv-tahiti/bin/python --no-deps -e teleop/televuer

sudo ufw allow 8012/tcp                       # the headset connects here
sudo ufw allow 8013/tcp                       # only while installing the certificate
teleop/tahiti/make_avp_cert.sh --serve
```

The last command prints a URL. On the Vision Pro:

1. Open that URL in Safari and allow the profile download.
2. In **Settings > General > VPN & Device Management**, install the profile.
3. In **Settings > General > About > Certificate Trust Settings**, turn on full trust for `xr-teleoperate local root`.
4. Press Ctrl-C on the laptop, then run `sudo ufw delete allow 8013/tcp`.

If the laptop's IP changes, run `teleop/tahiti/make_avp_cert.sh` again. The headset does not need to install anything new.

## Test in the browser first

The simulator runs the same IK, limits, collision avoidance and stop logic as the real program. It never loads the robot client, so it cannot command the robot.

```bash
./tahiti.sh sim                  # drag the hands in the browser, no headset needed
./tahiti.sh sim --input avp      # drive the simulated robot from the Vision Pro
```

Open <http://localhost:8080>, press **Start following**, and drag the arrows at each hand.

With `--input avp`, open the URL it prints on the Vision Pro (`https://<laptop-ip>:8012/`) and tap **Enter VR**. You see the robot at your own size, with its shoulders on your shoulders, so its arms overlay yours. Its head is hidden, and it has no end effector, so the arms stop at the wrists. A panel ahead of you tells you what to do.

It **starts on its own** once you are in VR with both hands in view: the robot's arms glide onto yours over about 2 seconds and follow you. At first your body size is estimated from your eye height. To fit it exactly, **hold both arms straight forward at shoulder height, palms down, for about a second** while it is following. That measures your shoulder height, shoulder width and arm length. Pinch both hands for 1 second to stop, and again to start. Stay in place while following, because your body position is fixed when it starts. `--manual-start` turns the automatic start off.

The Vision Pro tracks hands but not elbows, so the robot estimates each elbow from your forearm direction. In simulated tests the wrists matched within about 1 cm and the elbows within about 10-20 degrees. The real-robot program still defaults to `--map relative`, so pass `--map direct` there once you are happy with it in the simulator.

Before moving to the real robot, check that:

- Each hand moves the way you expect: forward, sideways, up and down.
- The hands stop cleanly at full reach and near the body. **Target error** grows when a target is out of reach.
- **Freeze**, **Stop** and **Simulate tracking loss** behave as described under Automatic stops.

The simulator takes the same `--arms`, `--vel-scale`, `--map`, `--waist` and `--hold-left-wrist` flags. It cannot show balance, motor behaviour, Wi-Fi delay, or the real camera view.

## Run

Put the Vision Pro and laptop on the robot's network. The head camera (teleimager, `MERAI_CAMERA_HOST`, default 192.168.0.51: the robot's Jetson, since 2026-12-02; it was on meraid4 at .50) is on at boot. If it is off, teleop switches it on at start; by hand: `python3 tools/services.py camera on` (or `camera restart`) in merai_sdk2 on the laptop.

```bash
export MERAI_DOMAIN_ID=33 MERAI_INTERFACE=wlp130s0f0
./tahiti.sh --arms right --vel-scale 0.3      # cautious first run
```

1. On the pad, press **LB+B** (READY), then **LB + D-pad right** (WALK_TELEOP).
2. Face the direction that should be the robot's forward. On the Vision Pro, open the URL the program prints and enter VR. Keep both hands in view.
3. A second person presses **r** on the laptop. Only your motion from this moment is applied. The pinch gesture is simulator-only for now.

| Key | Action |
|---|---|
| `r` | Start following. Press again to send the arms home |
| `f` | Freeze the arms where they are. `r` then sends them home |
| `q` or Ctrl-C | Arms home and quit. The robot keeps standing |

| Flag | Default | Effect |
|---|---|---|
| `--arms both/right/left` | `both` | Which arms follow |
| `--vel-scale` | `0.5` | Fraction of the joint speed limits |
| `--map relative/direct` | `relative` | `direct` copies your hand pose relative to your shoulder |
| `--waist` | off | Lets the IK turn the waist, which shifts the robot's balance |
| `--hold-left-wrist` | off | Holds the left wrist (roll, pitch, yaw) at home |
| `--head-axes` | `normal` | `normal`: `head_yaw_joint` turns the head, `head_pitch_joint` nods it. `swapped`: for a robot whose config has them the other way (d1-004 had it on 2026-11-25). `teleop/tahiti/check_head.py` prints which one the robot needs |
| `--no-head` | off | Keeps the robot's head still. By default it follows your head (yaw and pitch) while the arms follow your hands, and eases home otherwise |
| `--display-mode` | `immersive` | `immersive`: the head camera fills your view at its true field of view (79° x 64°), as if looking out of the robot's head. Once tracking starts, each frame is drawn where the robot's head points (measured), so you see it follow you and the picture's edge past its limits. The drawn robot is hidden while video is live. `ego`: the camera on a screen ahead, with the drawn robot. `pass-through`: no camera |
| `--video` | `webrtc` | `webrtc`: the headset takes the head camera's H.264 stream straight from the robot (teleimager, port 60001). The laptop only relays the WebRTC handshake, so the headset needs no robot certificate. It is capped at 3 Mbit/s in the Jetson's `/opt/merai/config/teleimager_server.yaml` (`webrtc: bitrate: max`; teleimager's default is 12 Mbit/s), applied with `tools/services.py camera restart`. Falls back to `jpeg` by itself if WebRTC gives no picture in 8 s. `jpeg`: the laptop pulls and forwards JPEGs (about 19 Mbit/s of Wi-Fi, which stalled the robot's joint data) |
| `--pedals` | off | Walks the robot with the Thrustmaster TFRP rudder pedals (needs `evdev` in `.venv-tahiti` and the pedals' udev rule; plug them in with your feet off). Right toe brake: forward. Left toe brake: backward. Both: stand. Rudder, left foot forward: turn right; right foot forward: turn left (`--rudder-turn left-foot-left` swaps it; ignored while a toe brake is pressed, so turns are in place). Walks only while the arms follow you, the robot is in WALK_TELEOP, the headset is in VR and the video is live. Anything else stops the robot, and the pedals must be released before it walks again. The mapping is the hand-off's own `drive.py` (`--pedals-dir`, default `~/Downloads/tfrp-pedal-drive-2026-11-23/tfrp-pedal-drive`) |
| `--walk-max-vx` / `--walk-max-yaw` / `--walk-ramp` / `--rudder-turn` | 0.3 m/s / 0.3 rad/s / 1.0 s | Full toe brake / full rudder speeds (at most 0.6 m/s / 0.7 rad/s, the walking policy's limits) and the pedal ramp, on top of the robot's own ramp |

## Automatic stops

- If a hand you are driving stops tracking, the arms hold. After 1 s they go home.
- If the video stops for 1 s, the arms freeze, and teleop will not start without live video.
- Tracking jumps are ignored.
- If the robot goes to `WALK_DECOUPLED`, teleop pauses until you press `r` again. If it stops walking or tilts past 20°, teleop ends.

## Left wrist

Since merai_sdk2 `b2b6c2b` (tahiti-d1-004, 2026-11-24) all six wrist joints are driven, with the URDF's limits, and the left wrist roll is back in service. Teleop drives the whole left wrist by default. `--hold-left-wrist` holds it at home.

## Not included yet

- The robot's head does not follow yours.
- There are no grippers or hands in the URDF, so nothing is gripped.
- Episode recording (`--record` in the Unitree program) is not connected.

## Inspire hands (finger teleop)

The Inspire FTP hands (RH56E2) are part of `tahiti_d1/tahiti_d1.urdf`. They mount on each
`*_wrist_yaw_link` 52 mm along the forearm, on its axis. Their meshes were copied into
`tahiti_d1/meshes`. The arm IK treats the fingers as rigid.

The Vision Pro sends 25 joints per hand. `teleop/tahiti/fingers.py` turns them into the hand's
6 motors (four finger curls, thumb bend, thumb rotation):

- **Simulator:** the robot's fingers follow yours, both on the web page and in VR.
- **Real robot:** `merai_manip.Hands` drives the hands at 30 Hz. This needs `merai_hand`
  running on the robot. If the hands don't answer within 3 s, the arms still run without them.
- **Which hand software (`--hand-backend`):**
  - `merai` (default) uses the robot's own hand service (`merai_hand`, through `merai_manip.Hands`).
  - `inspire` uses the Inspire SDK in `~/Documents/inspire_hand_ws`, on its DDS topics
    `rt/inspire_hand/ctrl|state/l|r` (DDS domain set by `--inspire-domain`, default 0).
    - **Setup, once:** run `teleop/tahiti/make_inspire_venv.sh`. It builds `.venv-inspire` on
      Python 3.10. The old `venv` folder in that workspace is missing its interpreter and files.
    - **Which driver:** the hands need an Inspire driver running (`Headless_driver_double.py`).
      With `--hand-driver`, this program runs that driver itself over Modbus TCP
      (`--left-hand-ip` default 192.168.123.210, `--right-hand-ip` default 192.168.123.211).
    - **Never use both backends at once.** If `merai_hand` is driving the hands, don't also run
      the Inspire driver.
- **When they move:** the fingers follow only while the arms are following. When you stop or
  freeze, the hands keep their grip.
- **Stop gesture:** a thumb-index pinch is now a grasp. To stop, touch your thumb to your
  little fingertip on both hands for 1 s, with the index away.
- **Options:**
  - `--no-fingers` (sim) or `--no-hands` (robot) turns finger teleop off and brings back the pinch.
  - `--hand-force` sets the grip force limit per finger in grams-force (default 1000).
  - `--hand-speed` sets finger speed, 0..1000.
- **Tuning:** if the fingers close too early or never fully close, adjust `FINGER_CURL`,
  `THUMB_BEND` and `THUMB_ROTATION` in `fingers.py`.

## Hands-free start and stop (real robot, `--map direct`)

- **Start:** it starts as soon as both hands are tracked. Your size is estimated from your
  height, and refit silently whenever your arms happen to be held straight forward and still.
- **Stop:** pinch thumb and index on both hands and hold 1 s; the arms go home. Both hands,
  because a one-hand pinch is a grasp. The robot's fingers close with your pinch.
- **Restart:** take your hands out of view and bring them back.
- **Losing your hands:** if the headset loses them, the arms go home.
- **Keys:** they still work. `--keys-only` turns the automatic start off.
- **In VR** (pass-through mode): the robot is drawn from its measured joints.
  `--no-robot-view` turns it off.

## Talking through the robot: `--voice-convert` and `--gemini`

The person in front of the robot talks to it; you answer, and the robot's speaker says your words
in another voice. Gemini listens along and suggests what you could say.

```
person --> robot mic --> this laptop's speakers/headset (you hear them)
                    \--> Gemini Live (+ head camera, 1 frame/s) --> suggested reply, as text in VR
you --> headset mic --> voice conversion (Seed-VC, GPU) --> robot speaker
```

```bash
# once: put the key in the repo's .env (git-ignored; see .env.example), or export GEMINI_API_KEY
#   GEMINI_API_KEY=...                    # https://aistudio.google.com/apikey
./tahiti.sh --domain-id 34 --map direct --voice-mode operator      # you talk, as omega
./tahiti.sh --domain-id 34 --map direct --voice-mode gemini        # Gemini talks, as the robot
```

Two modes, picked at start with `--voice-mode`:

| | `operator` | `gemini` |
|---|---|---|
| The person (robot mic) | on this laptop's speakers, to Gemini, as a PERSON subtitle | same |
| Who answers | you: your mic, converted to omega (`--voice-convert VOICE` for another), out of the robot | Gemini Live, aloud through the robot's speaker (`--gemini-voice`, default Puck) |
| ROBOT subtitle | Gemini's suggested reply, for you to say | what Gemini says |

The robot's mic is quiet (speech about -40 dBFS, where Gemini hears nothing), so it gets automatic
gain of up to +24 dB before Gemini and the laptop speakers. While Gemini talks in `gemini` mode the
gain is held to +6 dB, so the echo canceller's leftovers do not make Gemini interrupt itself. The
mic levels go into `voice-chat.log` every 10 s.

- **Wear a headset** on the laptop: you hear the person in it and speak into its mic. With open
  laptop speakers and mic, the person's own voice would leak into the converter and come back out
  of the robot.
- **Starts on its own** with teleop, nothing to press, and never moves the robot. The voice is
  converted only while you speak (a level gate, plus noise and background-voice removal); nothing
  is sent to the robot while you are quiet. Delay: about 0.3 s for the conversion plus the network.
- **Subtitles under the camera picture:** PERSON (what Gemini heard) and ROBOT (Gemini's suggestion).
  They show the newest two lines of each and clear 6 s after the last word. Problems show as a
  yellow "Voice chat: …" or "Your voice: …" line, and teleop carries on. "Your voice: loading…"
  shows for about 7 s at start, while the model loads.
  - `ego`: over the bottom of the video screen. Immersive: fixed low in your view.
- **Echo:** the robot's mic is echo-cancelled against its own speaker, so neither Gemini nor your
  headset hears your converted voice back.
- **Robot side:** it needs `merai_audio` running (on the robot's Jetson, 192.168.0.51, since 2026-12-02), with the mic and speaker on
  (`python3 tools/services.py` in merai_sdk2 shows the status).
- **Each part runs in its own process,** so network, audio or GPU trouble cannot slow the arm loop.
  A crashed part restarts after 5 s. Logs: `~/.cache/xr_teleoperate/voice-chat.log` and
  `voice-convert.log`.
- **How Gemini sees:** with WebRTC video, the headset sends one frame a second to the laptop, so
  the robot's Wi-Fi carries nothing extra. With JPEG video the laptop uses its own frames.
- **Gemini sessions** last: context compression keeps them going past the 2-minute audio and video
  limit, and a session the server closes resumes on its own.

### Product knowledge (Meril brochures)

Gemini answers questions about Meril products from the company's own documents, not the web.
Build the index once from the folder of brochures (PDF) and the USP sheet (xlsx). Rerun it
when documents change; files already read are cached, so only new ones cost time:

```bash
env -u PYTHONPATH .venv-tahiti/bin/python teleop/tahiti/knowledge.py build ~/Documents/Meril_Products
env -u PYTHONPATH .venv-tahiti/bin/python teleop/tahiti/knowledge.py search "Myval sizes"   # try it
```

- **Reading the documents:** brochures with real text are read locally. Brochures whose text is
  only in pictures (about half) are read page by page by Gemini.
- **What is stored:** the index (text passages, embeddings, and a one-line catalog of every
  document) goes in `~/.cache/xr_teleoperate/knowledge/`.
- **In a conversation:**
  - Gemini gets the catalog in its instructions and a `lookup_products` tool. This program
    answers the tool from the local index in well under a second: keyword and meaning search,
    merged.
  - For questions that are not about Meril products, Gemini may use Google Search.
  - Each lookup is logged in `voice-chat.log`.
- **Both voice modes use it.** In `operator` mode it makes the suggested replies accurate.
- **Without an index,** Gemini works as before.
- **Flags** on `voice_chat.py`: `--no-knowledge` turns the lookups off, `--no-web-search` turns
  Google Search off.

### Voice conversion setup (once)

It uses [voice_clone](../manipulation/voice_clone) (Seed-VC "tiny", the real-time model), in
voice_clone's own Python environment: torch with CUDA, never `.venv-tahiti`. Teleop finds it at
`../manipulation/voice_clone` or `$VOICE_CLONE`. The robot SDK needs Python 3.11+, so a small helper
in `.venv-tahiti` streams the converted audio to the robot's speaker.

Measured on this laptop (RTX 5080, on battery, so 0.3 s blocks): 70 ms of GPU time per block on
average, with no late blocks. A test clip converted to `kore` scored 0.92 speaker similarity to
kore (the source voice scored 0.64), and Whisper read back 99% of the characters.

```bash
cd ../manipulation/voice_clone && ./setup.sh     # once; the models (2.4 GB) download on the first run
```

Voices: the voice_clone presets (puck, fenrir, michael, onyx, echo, kore, aoede, heart, bella,
nova, sky, george, emma, omega, alpha) or any clean 5–25 s WAV of a voice you have permission to use.

| Flag | Effect |
|---|---|
| `--voice-mode operator\|gemini` | the whole voice setup in one switch (above) |
| `--voice-convert VOICE` | your voice, converted to VOICE, out of the robot's speaker |
| `--voice-mic SOURCE` | the PipeWire mic to use (default: the system's default mic) |
| `--gemini` | Gemini listens and suggests replies, silently |
| `--gemini-speak` | instead, Gemini answers aloud through the robot's speaker, as the robot (not with `--voice-convert`) |
| `--gemini-model` | Gemini Live model (default `gemini-3.8-live`, or `$GEMINI_LIVE_MODEL`) |
| `--gemini-voice` | Gemini's voice with `--gemini-speak` (default `Puck`) |
| `--gemini-prompt` | Gemini's instructions, replacing the built-in ones |
| `--gemini-no-vision` | Gemini does not see the camera |
| `--gemini-no-monitor` | the person's voice is not played on this laptop |

Tests without teleop (Ctrl-C stops):

```bash
VC="env -u PYTHONPATH ../manipulation/voice_clone/.venv/bin/python teleop/tahiti/voice_convert.py"
$VC --list                                            # voices and microphones
$VC --voice puck --out local                          # hear yourself converted (headphones)
MERAI_DOMAIN_ID=34 MERAI_INTERFACE=wlp130s0f0 $VC --voice puck      # out of the robot's speaker

P=".venv-tahiti/bin/python teleop/tahiti/voice_chat.py"
env -u PYTHONPATH $P --audio local --no-vision        # Gemini on the laptop mic, replies printed
MERAI_DOMAIN_ID=34 MERAI_INTERFACE=wlp130s0f0 env -u PYTHONPATH $P   # the robot's mic + camera
./tahiti.sh sim --input avp --voice-mode operator   # or gemini: both modes in the Vision Pro, laptop audio
```

When run alone, `voice_chat.py` reads the camera through `merai_manip.Camera`, which receives the
full-rate JPEG stream. That is fine for a test, but teleop's way is lighter on the robot's Wi-Fi.
