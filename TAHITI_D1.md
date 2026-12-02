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

Put the Vision Pro and laptop on the robot's network. The head camera (teleimager, `MERAI_CAMERA_HOST`, default 192.168.0.50) is on at boot. If it is off, teleop switches it on at start; by hand: `python3 tools/services.py camera on` (or `camera restart`) in merai_sdk2 on the laptop.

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
| `--video` | `webrtc` | `webrtc`: the headset takes the head camera's H.264 stream straight from the robot (teleimager, port 60001). The laptop only relays the WebRTC handshake, so the headset needs no robot certificate. Cap it in the robot's `~/.config/teleimager/teleimager_server.yaml`, `webrtc: bitrate: max: 3000000` (default 12 Mbit/s; it ran at 5 Mbit/s), then `tools/services.py camera restart`. Falls back to `jpeg` by itself if WebRTC gives no picture in 8 s. `jpeg`: the laptop pulls and forwards JPEGs (about 19 Mbit/s of Wi-Fi, which stalled the robot's joint data) |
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

## Voice chat (Gemini Live), `--gemini`

People near the robot talk to it, and Gemini answers through the robot's speaker. In the headset,
both sides appear as subtitles under the camera picture. This laptop's speakers play what the person
says (the robot's mic). Gemini also sees the head camera, about one frame a second, so it can answer
"what do you see?".

```bash
export GEMINI_API_KEY=...                 # https://aistudio.google.com/apikey
./tahiti.sh --domain-id 34 --map direct --gemini
```

- **Starts on its own** with teleop, with nothing to press. It never moves the robot. If it fails
  (no key, no network, the robot's audio off), the problem shows as a yellow "Voice chat: …" line in
  the headset and teleop carries on.
- **Robot side:** it needs `merai_audio` running, with the mic and speaker on
  (`python3 tools/services.py` in merai_sdk2 shows the status).
- **Talking over the robot works.** The robot's mic is echo-cancelled against its own speaker, so
  Gemini does not hear itself and stops when someone interrupts.
- **Where the subtitles are:**
  - `ego`: over the bottom of the video screen.
  - immersive: fixed low in your view.
  - They show the newest two lines from each side and clear 6 s after the last word.
- **How Gemini sees:** with WebRTC video, the headset sends one frame a second to the laptop, so
  the robot's Wi-Fi carries nothing extra. With JPEG video the laptop uses its own frames.
- **Runs in its own process.** Network or audio trouble cannot slow the arm loop. If it crashes it
  restarts after 5 s. Log: `~/.cache/xr_teleoperate/voice-chat.log`.
- **Sessions:**
  - Sessions are long: context compression keeps them going past Gemini's 2-minute limit for
    audio and video.
  - When the server closes a session, it resumes on its own.

| Flag | Effect |
|---|---|
| `--gemini-model` | Gemini Live model (default `gemini-3.8-live`, or `$GEMINI_LIVE_MODEL`) |
| `--gemini-voice` | voice name (default `Puck`; e.g. `Charon`, `Kore`, `Fenrir`, `Aoede`) |
| `--gemini-prompt` | the robot's persona, replacing the built-in one |
| `--gemini-no-vision` | Gemini does not see the camera |
| `--gemini-no-monitor` | nothing on this laptop's speakers |

Test without teleop (prints the conversation; Ctrl-C stops):

```bash
P=".venv-tahiti/bin/python teleop/tahiti/voice_chat.py"
env -u PYTHONPATH $P --audio local --no-vision        # laptop mic + speakers, no robot (use headphones)
MERAI_DOMAIN_ID=34 MERAI_INTERFACE=wlp130s0f0 env -u PYTHONPATH $P   # the robot's mic + speaker + camera
./tahiti.sh sim --input avp --gemini                  # subtitles in the Vision Pro, laptop audio
```

When run alone, `voice_chat.py` reads the camera through `merai_manip.Camera`, which receives the
full-rate JPEG stream. That is fine for a test, but teleop's way is lighter on the robot's Wi-Fi.
