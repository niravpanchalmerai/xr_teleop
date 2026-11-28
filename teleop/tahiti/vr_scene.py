"""The simulated robot inside the Vision Pro, on a dedicated WebXR page.

Vuer's page did not display its scene on the headset, so the simulator serves
vr_page.html instead: a small WebGL renderer with no dependencies. It reads the
head and hands from the XR frame loop and draws the robot, with the robot's
shoulders on your shoulders so its arms overlay yours.

Import this only after parsing arguments: Vuer's config library reads sys.argv.
"""

from __future__ import annotations

import asyncio
import json
from multiprocessing import Array, Value
from pathlib import Path

import cv2
import numpy as np
import trimesh
from aiohttp import web

from .calibration import UP, OperatorPose
from .vuer_bridge import TahitiVuer

PAGE_PATH = Path(__file__).with_name("vr_page.html")
# The head would sit inside your own head in this view.
HIDDEN_LINKS = ("head_yaw_link", "head_pitch_link")
# Links that move sideways with the arms: arm links and the Inspire hands.
ARM_PARTS = ("shoulder", "elbow", "wrist", "base_link", "palm", "thumb", "index", "middle", "ring", "little")
SHOULDERS_BELOW_EYES = 0.25   # m, until a calibration measures it
SHOULDERS_BEHIND_EYES = 0.09  # m
REPLACE_DISTANCE = 0.15       # m the head moves before the idle robot re-places itself
REPLACE_ANGLE = np.radians(25.0)
STATUS_MAX_BYTES = 480
VIEW_MAX_BYTES = 512
OFFER_PATH = "/tahiti-camera-offer"   # WebRTC handshake, passed on to the robot's camera server
VIDEO_MAX_BYTES = 1 << 20      # one JPEG frame
VIDEO_JPEG_QUALITY = 75


def _pack_meshes(visuals: dict, names: list[str]) -> tuple[bytes, dict]:
    """One binary blob: for each link, float32 [xyz nxnynz] vertices, then uint16 indices."""
    chunks, links, offset = [], [], 0
    for name in names:
        vertices, faces, color = visuals[name]
        normals = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).vertex_normals
        vertex_bytes = np.hstack([vertices, normals]).astype(np.float32).tobytes()
        index_bytes = faces.astype(np.uint16).ravel().tobytes()
        padding = b"\0" * (-len(index_bytes) % 4)
        links.append({"name": name, "color": [c / 255.0 for c in color],
                      "vertices": len(vertices), "indices": int(faces.size),
                      "vertexOffset": offset, "indexOffset": offset + len(vertex_bytes)})
        chunks += [vertex_bytes, index_bytes, padding]
        offset += len(vertex_bytes) + len(index_bytes) + len(padding)
    return b"".join(chunks), {"links": links}


class VRRobot(TahitiVuer):
    def __init__(self, visuals: dict, links: list[str], shoulders: dict[str, np.ndarray], **kwargs) -> None:
        self.link_index = [(i, name) for i, name in enumerate(links)
                           if name in visuals and name not in HIDDEN_LINKS]
        self._mesh_blob, self._mesh_meta = _pack_meshes(visuals, [n for _, n in self.link_index])
        self._arm_sign = np.array([0.0 if not any(p in n for p in ARM_PARTS)
                                   else (1.0 if n.startswith("left_") else -1.0)
                                   for _, n in self.link_index])
        self._shoulder_mid = (shoulders["left"] + shoulders["right"]) / 2.0
        self._shoulder_half = float(abs(shoulders["left"][1] - shoulders["right"][1]) / 2.0)
        self._scene = Array("d", 16 + 7 * len(self.link_index))
        self._scene_seq = Value("Q", 0)
        self._status = Array("c", STATUS_MAX_BYTES)
        self._video = Array("B", VIDEO_MAX_BYTES, lock=True)
        self._video_len = Value("i", 0)
        self._video_seq = Value("Q", 0)
        self._status_seq = Value("Q", 0)
        self._view = Array("c", VIEW_MAX_BYTES)
        self._aim = Array("d", 5)        # valid, forward x, forward z, yaw, pitch
        self._aim_seq = Value("Q", 0)
        self._view.value = b'{"mode": "ego"}'
        self._last_status: list[str] = []
        self._arm_offset = 0.0
        self._body = np.eye(4)
        self._placed_at: tuple[np.ndarray, np.ndarray] | None = None
        super().__init__(use_hand_tracking=True, binocular=False, img_shape=(480, 640),
                         display_mode="pass-through", zmq=False, webrtc=False, **kwargs)

    # --- called by the simulator ----------------------------------------------
    def _set_body(self, shoulder_mid: np.ndarray, forward: np.ndarray, scale: float, arm_offset: float) -> None:
        right = np.cross(forward, UP)
        rotation = np.column_stack([forward, -right, UP]) * scale
        body = np.eye(4)
        body[:3, :3] = rotation
        body[:3, 3] = shoulder_mid - rotation @ self._shoulder_mid
        self._body, self._arm_offset = body, arm_offset

    def follow_head(self, head: np.ndarray) -> None:
        """Before starting, keep the robot on your body as you settle in."""
        if not np.any(head):
            return
        forward = -head[:3, 2].copy()
        forward[1] = 0.0
        norm = np.linalg.norm(forward)
        if norm < 0.2:
            return
        forward /= norm
        position = head[:3, 3]
        if self._placed_at is not None:
            moved = np.linalg.norm(position - self._placed_at[0])
            turned = np.arccos(np.clip(forward @ self._placed_at[1], -1.0, 1.0))
            if moved < REPLACE_DISTANCE and turned < REPLACE_ANGLE:
                return
        self._placed_at = (position.copy(), forward.copy())
        self._set_body(position - UP * SHOULDERS_BELOW_EYES - forward * SHOULDERS_BEHIND_EYES, forward, 1.0, 0.0)

    def place_on_operator(self, pose: OperatorPose, robot_per_operator: float) -> None:
        """Draw the robot at your size, shoulders on your shoulders, wrists on your wrists."""
        scale = 1.0 / robot_per_operator
        self._set_body(pose.shoulder_mid, pose.forward, scale, (pose.half_width - scale * self._shoulder_half) / scale)
        self._placed_at = None

    def publish(self, positions: np.ndarray, quats: np.ndarray) -> None:
        """Link poses in the pelvis frame ([x y z], [w x y z]), one row per URDF link."""
        rows = [i for i, _ in self.link_index]
        if not (np.all(np.isfinite(positions[rows])) and np.all(np.isfinite(quats[rows]))):
            return    # keep the last good pose rather than draw garbage
        p = positions[rows].copy()
        p[:, 1] += self._arm_sign * self._arm_offset
        q = quats[rows]
        links = np.hstack([p, q[:, 1:], q[:, :1]]).ravel()
        packed = np.concatenate([self._body.ravel(order="F"), links])
        with self._scene.get_lock():
            self._scene[:] = packed.tolist()
        with self._scene_seq.get_lock():
            self._scene_seq.value += 1

    def render_to_xr(self, bgr: np.ndarray) -> None:
        """A camera frame (BGR) for the headset's video screen. Called by CameraFeed."""
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, VIDEO_JPEG_QUALITY])
        if not ok or len(jpeg) > VIDEO_MAX_BYTES:
            return
        data = jpeg.tobytes()
        with self._video.get_lock():
            self._video[:len(data)] = data
            self._video_len.value = len(data)
        with self._video_seq.get_lock():
            self._video_seq.value += 1

    def set_view(self, mode: str, camera: dict | None = None, webrtc: str | None = None) -> None:
        """How the page shows the camera. "immersive" fills the view at the camera's field of
        view and needs camera = {width, height, fx, fy, ppx, ppy} in pixels; else a screen.
        webrtc: the camera server's /offer URL. The page sends its WebRTC offer to this server
        (OFFER_PATH), which passes it on, so the headset never has to trust the robot's own
        certificate (Safari refused it: "Load failed", 2026-11-28). The video itself still goes
        robot -> headset directly; WebRTC encrypts it without any web certificate."""
        view = {"mode": mode}
        if webrtc:
            view["webrtc"] = OFFER_PATH
            view["webrtc_upstream"] = webrtc
        if mode == "immersive" and camera:
            view.update({k: round(float(camera[k]), 3) for k in ("width", "height", "fx", "fy", "ppx", "ppy")})
        with self._view.get_lock():
            self._view.value = json.dumps(view).encode()[:VIEW_MAX_BYTES - 1]

    def set_camera_aim(self, forward: np.ndarray | None, yaw: float = 0.0, pitch: float = 0.0) -> None:
        """Where the robot's head camera points: the calibrated straight-ahead (headset frame,
        y up) turned by the measured head yaw (+left) and pitch (+down). None: not calibrated
        yet, so immersive video stays fixed to the view."""
        values = [0.0] * 5
        if forward is not None and np.all(np.isfinite([yaw, pitch])):
            f = np.array([forward[0], forward[2]], dtype=float)
            n = np.linalg.norm(f)
            if n > 1e-6:
                values = [1.0, *(f / n), float(yaw), float(pitch)]
        with self._aim.get_lock():
            if list(self._aim[:]) == values:
                return
            self._aim[:] = values
        with self._aim_seq.get_lock():
            self._aim_seq.value += 1

    def set_status(self, lines: list[str]) -> None:
        if lines == self._last_status:
            return
        self._last_status = list(lines)
        encoded = "\n".join(lines).encode("ascii", "replace")[:STATUS_MAX_BYTES - 1]
        with self._status.get_lock():
            self._status.value = encoded
        with self._status_seq.get_lock():
            self._status_seq.value += 1

    # --- runs in the Vuer server process ------------------------------------------
    def _page_html(self, vuer) -> str:
        return PAGE_PATH.read_text()

    def _extra_routes(self, vuer) -> None:
        async def meta(request):
            return web.json_response(self._mesh_meta, headers={"Cache-Control": "no-store"})

        async def blob(request):
            return web.Response(body=self._mesh_blob, content_type="application/octet-stream",
                                headers={"Cache-Control": "no-store"})

        async def camera_offer(request):
            """The page's WebRTC offer, passed on to the robot's camera server."""
            import aiohttp

            with self._view.get_lock():
                upstream = json.loads(self._view.value or b"{}").get("webrtc_upstream")
            if not upstream:
                return web.json_response({"error": "no WebRTC camera"}, status=404)
            try:
                offer = await request.json()
                timeout = aiohttp.ClientTimeout(total=10)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    # The robot's camera server has a self-signed certificate: this is the robot we
                    # configured (MERAI_CAMERA_HOST), on the local network.
                    async with session.post(upstream, json=offer, ssl=False) as reply:
                        body = await reply.text()
                        return web.Response(text=body, status=reply.status, content_type="application/json",
                                            headers={"Cache-Control": "no-store"})
            except Exception as e:
                return web.json_response({"error": f"camera server: {e}"}, status=502)

        vuer._add_route("/tahiti-robot.json", meta)
        vuer._add_route("/tahiti-robot.bin", blob)
        vuer._add_route(OFFER_PATH, camera_offer, method="POST")

    async def _xr_sender(self, ws) -> None:
        scene_seq = status_seq = video_seq = None
        sent_view = aim_seq = None
        while not ws.closed:
            if self._video_seq.value != video_seq:
                video_seq = self._video_seq.value
                with self._video.get_lock():
                    frame = bytes(self._video[:self._video_len.value])
                if frame:
                    await ws.send_bytes(frame)
            message = {}
            if self._scene_seq.value != scene_seq:
                scene_seq = self._scene_seq.value
                with self._scene.get_lock():
                    scene = np.array(self._scene[:])
                # A NaN would make the page's JSON.parse fail and drop the whole message.
                scene = np.nan_to_num(scene, nan=0.0, posinf=0.0, neginf=0.0)
                message["body"] = np.round(scene[:16], 5).tolist()
                message["links"] = np.round(scene[16:], 5).tolist()
            if self._status_seq.value != status_seq:
                status_seq = self._status_seq.value
                with self._status.get_lock():
                    message["status"] = self._status.value.decode("ascii", "replace").split("\n")
            with self._view.get_lock():
                view = self._view.value
            if self._aim_seq.value != aim_seq:
                aim_seq = self._aim_seq.value
                with self._aim.get_lock():
                    valid, fx, fz, yaw, pitch = self._aim[:]
                message["camera"] = ({"forward": [round(fx, 5), round(fz, 5)], "yaw": round(yaw, 4),
                                      "pitch": round(pitch, 4)} if valid else None)
            if view != sent_view:
                sent_view = view
                message["view"] = json.loads(view)
            if message:
                await ws.send_str(json.dumps(message))
            await asyncio.sleep(1.0 / 30.0)


def shoulder_positions(kinematics, ready_pose: np.ndarray) -> dict[str, np.ndarray]:
    kinematics.update(ready_pose)
    return {side: kinematics.link_pose(f"{side}_shoulder_pitch_link")[0] for side in ("left", "right")}

