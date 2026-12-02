"""TeleVuer with hand input read directly from the WebXR frame loop.

Vuer's hand stream runs on a browser timer inside its React page, and on the
Vision Pro it can stay silent during VR. This module adds a small script to the
served page. It reads the head, wrists and pinch from each XR frame, the one loop
that must keep running for VR to display, and sends them over its own websocket.
It also reports the VR session state, so a failure is visible in the terminal.

Vuer's own HAND_MOVE stream is still accepted whenever the script is not sending.

Import this only after parsing arguments: Vuer's config library reads sys.argv.
"""

from __future__ import annotations

import asyncio
import json
import time
from multiprocessing import Value

from aiohttp import WSMsgType, web
from aiohttp.hdrs import UPGRADE
from televuer.televuer import TeleVuer

XR_SOCKET_PATH = "/tahiti-xr"
XR_STREAM_TIMEOUT_S = 1.0

XR_SCRIPT = """
(() => {
  const url = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "%(path)s";
  let ws = null, lastConnect = -1e9;
  const send = (m) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); };
  const connect = () => {
    const now = performance.now();
    if ((ws && ws.readyState <= 1) || now - lastConnect < 1000) return;
    lastConnect = now;
    try { ws = new WebSocket(url); ws.onopen = () => send({k: "status", text: "page open, not in VR"}); }
    catch (e) { /* retried from the next timer or XR frame */ }
  };
  const mat = (m) => Array.from(m, (v) => +v.toFixed(5));
  // WebXR hand joints in their standard order, for finger teleop.
  const JOINTS = ["wrist", "thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip", ...["index-finger", "middle-finger", "ring-finger", "pinky-finger"].flatMap((f) => ["metacarpal", "phalanx-proximal", "phalanx-intermediate", "phalanx-distal", "tip"].map((j) => f + "-" + j))];
  const joints = (frame, hand, space) => {
    const out = [];
    for (const name of JOINTS) {
      const p = joint(frame, hand, name, space);
      if (!p) return null;
      const v = p.transform.position;
      out.push(+v.x.toFixed(4), +v.y.toFixed(4), +v.z.toFixed(4));
    }
    return out;
  };
  const joint = (frame, hand, name, space) => {
    const j = hand.get(name);
    return j ? frame.getJointPose(j, space) : null;
  };
  const attach = async (session, mode) => {
    send({k: "status", text: "VR session started (" + mode + ")"});
    session.addEventListener("end", () => send({k: "status", text: "VR session ended"}));
    let space = null, spaceType = "";
    for (const type of ["local-floor", "local"]) {
      try { space = await session.requestReferenceSpace(type); spaceType = type; break; } catch (e) {}
    }
    if (!space) { send({k: "status", text: "VR error: no reference space"}); return; }
    let last = -1e9, lastStatus = -1e9;
    const loop = (t, frame) => {
      session.requestAnimationFrame(loop);
      try {
        connect();
        if (t - last < 18) return;
        last = t;
        const msg = {k: "pose"}, hands = [], problems = [];
        const viewer = frame.getViewerPose(space);
        if (viewer) msg.head = mat(viewer.transform.matrix);
        for (const source of session.inputSources) {
          if (!source.hand) continue;
          try {
            const wrist = joint(frame, source.hand, "wrist", space);
            if (!wrist) continue;
            msg[source.handedness] = mat(wrist.transform.matrix);
            hands.push(source.handedness);
            const a = joint(frame, source.hand, "thumb-tip", space);
            const b = joint(frame, source.hand, "index-finger-tip", space);
            if (a && b) {
              const p = a.transform.position, q = b.transform.position;
              msg[source.handedness + "Pinch"] = Math.hypot(p.x - q.x, p.y - q.y, p.z - q.z);
            }
            const fingers = joints(frame, source.hand, space);
            if (fingers) msg[source.handedness + "Joints"] = fingers;
          } catch (e) { problems.push(source.handedness + " hand: " + e); }
        }
        send(msg);
        if (t - lastStatus > 1000) {
          lastStatus = t;
          send({k: "status", text: "in VR (" + spaceType + "), session " + session.visibilityState +
                ", input sources " + session.inputSources.length +
                ", hands: " + (hands.sort().join(" and ") || "none") +
                (problems.length ? ", errors: " + problems.join("; ") : "")});
        }
      } catch (e) { send({k: "status", text: "VR error: " + e}); }
    };
    session.requestAnimationFrame(loop);
  };
  connect();
  setInterval(connect, 1000);
  if (!navigator.xr) return;
  const proto = Object.getPrototypeOf(navigator.xr);
  const requestSession = proto.requestSession;
  proto.requestSession = function (mode, init) {
    const started = requestSession.call(this, mode, init);
    started.then((s) => attach(s, mode),
                 (e) => send({k: "status", text: "VR could not start: " + e}));
    return started;
  };
})();
""" % {"path": XR_SOCKET_PATH}


class TahitiVuer(TeleVuer):
    def __init__(self, *args, **kwargs) -> None:
        # Shared with the server process TeleVuer forks at the end of its __init__.
        self.hand_events = Value("Q", 0)
        self.open_sockets = Value("i", 0)
        self.xr_sockets = Value("i", 0)     # from the frame-loop script; an old cached page has none
        # Samples received per source. A hand held perfectly still is still tracked,
        # so freshness has to come from these and not from the pose values changing.
        self.samples = {key: Value("Q", 0) for key in ("head", "left", "right")}
        self._xr_stream_t = Value("d", -1e9)
        self._last_report = ""
        # The page's own video: how old its picture was (s) and when it said so, and
        # whether it asked for the JPEG path because WebRTC did not work.
        self._video_age = Value("d", 0.0)
        self._video_report_t = Value("d", -1e9)
        self._jpeg_wanted = Value("b", False)
        super().__init__(*args, **kwargs)

    def video_report(self) -> tuple[float, float] | None:
        """(picture age the page reported, monotonic time it arrived), or None if none yet."""
        at = self._video_report_t.value
        return None if at < 0 else (self._video_age.value, at)

    def jpeg_requested(self) -> bool:
        return bool(self._jpeg_wanted.value)

    def _count_sample(self, key: str) -> None:
        with self.samples[key].get_lock():
            self.samples[key].value += 1

    def _count_socket(self, delta: int) -> None:
        with self.open_sockets.get_lock():
            self.open_sockets.value += delta

    def _vuer_run(self) -> None:
        # Runs in the server process.
        vuer = self.vuer
        downlink, socket_index = vuer.downlink, vuer.socket_index

        async def counted(request, ws):
            self._count_socket(1)
            try:
                return await downlink(request, ws)
            finally:
                self._count_socket(-1)

        async def index(request):
            if request.headers.get(UPGRADE, "").lower().strip() == "websocket":
                return await socket_index(request)
            return web.Response(text=self._page_html(vuer), content_type="text/html",
                                headers={"Cache-Control": "no-store"})

        vuer.downlink = counted
        vuer.socket_index = index
        vuer._socket(XR_SOCKET_PATH, self._xr_socket)
        self._extra_routes(vuer)
        super()._vuer_run()

    def _page_html(self, vuer) -> str:
        html = (vuer.client_root / "index.html").read_text()
        return html.replace("<head>", f"<head><script>{XR_SCRIPT}</script>", 1)

    def _extra_routes(self, vuer) -> None:
        """Subclasses add HTTP routes here."""

    async def _xr_sender(self, ws) -> None:
        """Subclasses stream data to the page here."""

    def _on_xr_binary(self, data: bytes) -> None:
        """Binary messages from the page (subclasses: camera frames for the voice chat)."""

    async def _xr_socket(self, request, ws) -> None:
        self._count_socket(1)
        with self.xr_sockets.get_lock():
            self.xr_sockets.value += 1
        sender = asyncio.create_task(self._xr_sender(ws))
        try:
            async for message in ws:
                if message.type == WSMsgType.BINARY:
                    self._on_xr_binary(message.data)
                    continue
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(message.data)
                except ValueError:
                    continue
                if isinstance(data, dict):
                    self._on_xr_message(data)
        finally:
            sender.cancel()
            with self.xr_sockets.get_lock():
                self.xr_sockets.value -= 1
            self._count_socket(-1)

    def _on_xr_message(self, data: dict) -> None:
        kind = data.get("k")
        if kind == "status":
            text = str(data.get("text", ""))[:200]
            if text != self._last_report:
                self._last_report = text
                print(f"[headset] {text}", flush=True)
        elif kind == "video":
            try:
                age = float(data.get("age"))
            except (TypeError, ValueError):
                age = None
            if age is not None and age >= 0.0:
                self._video_age.value = age
                self._video_report_t.value = time.monotonic()
            if data.get("fallback"):
                self._jpeg_wanted.value = True
        elif kind == "pose":
            self._xr_stream_t.value = time.monotonic()
            with self.hand_events.get_lock():
                self.hand_events.value += 1
            head = data.get("head")
            if isinstance(head, list) and len(head) == 16:
                with self.head_pose_shared.get_lock():
                    self.head_pose_shared[:] = [float(v) for v in head]
                self._count_sample("head")
            for side in ("left", "right"):
                if self._store_hand(side, data.get(side), data.get(f"{side}Pinch")):
                    self._store_fingers(side, data.get(f"{side}Joints"))

    def _store_fingers(self, side: str, data) -> None:
        """25 joint positions, or zeros (reads as untracked) when this frame had none."""
        values = [0.0] * 75
        if isinstance(data, (list, tuple)) and len(data) == 75:
            try:
                values = [float(v) for v in data]
            except (TypeError, ValueError):
                pass
        shared = getattr(self, f"{side}_hand_position_shared")
        with shared.get_lock():
            shared[:] = values

    def _store_hand(self, side: str, data, pinch) -> bool:
        if not isinstance(data, (list, tuple)) or len(data) < 16:
            return False
        try:
            wrist = [float(v) for v in data[:16]]
        except (TypeError, ValueError):
            return False
        arm = getattr(self, f"{side}_arm_pose_shared")
        with arm.get_lock():
            arm[:] = wrist
        shared = getattr(self, f"{side}_hand_pinchValue_shared")
        with shared.get_lock():
            shared.value = float(pinch) if isinstance(pinch, (int, float)) else 0.0
        with self.motion_data_ready_shared.get_lock():
            self.motion_data_ready_shared.value = True
        self._count_sample(side)
        return True

    async def on_cam_move(self, event, session, fps=60):
        if time.monotonic() - self._xr_stream_t.value < XR_STREAM_TIMEOUT_S:
            return    # this is the browser's pre-VR camera, not the headset
        await super().on_cam_move(event, session, fps)
        self._count_sample("head")

    async def on_hand_move(self, event, session, fps=60):
        if time.monotonic() - self._xr_stream_t.value < XR_STREAM_TIMEOUT_S:
            return    # the XR frame loop is already delivering these poses
        value = event.value if isinstance(event.value, dict) else {}
        with self.hand_events.get_lock():
            self.hand_events.value += 1
        for side in ("left", "right"):
            state = value.get(f"{side}State")
            pinch = state.get("pinchValue") if isinstance(state, dict) else None
            data = value.get(side)
            if self._store_hand(side, data, pinch):
                # Vuer sends 25 column-major 4x4 joint matrices; keep the positions.
                joints = None
                if isinstance(data, (list, tuple)) and len(data) >= 400:
                    joints = [data[16 * i + 12 + k] for i in range(25) for k in range(3)]
                self._store_fingers(side, joints)
