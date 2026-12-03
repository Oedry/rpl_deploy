#!/usr/bin/env python3
"""
server.py — Interface web de téléopération du G1 (simulation MuJoCo ET robot réel).

Ce serveur ne connaît que des topics ROS 2 : il est donc identique en simulation
et sur le vrai G1.

  Entrées ROS 2 (caméra D435i)  /g1/d435i/color/image_raw
                                /g1/d435i/depth/image_raw      (vue Profondeur)
                                /g1/d435i/lidar_overlay        (vue LiDAR)
  Sorties ROS 2                 /g1/cmd_vel          geometry_msgs/Twist  (20 Hz, toujours)
                                /g1/teleop/estop     std_msgs/Bool        (20 Hz, toujours)

  Web : http://127.0.0.1:8080   (manette ou clavier, dans le navigateur)
  Agent : CLI g1ctl.py (Mistral Vibe), voir AGENT_GUIDE.md

Variables d'environnement : TELEOP_HOST (127.0.0.1), TELEOP_PORT (8080),
TELEOP_HUMAN_MAX="0.6,0.4,1.0", TELEOP_AGENT_MAX="0.3,0.2,0.5",
TELEOP_TOKEN_FILE (/workspace/exports/teleop_agent_token),
TELEOP_FAKE=1 (démo sans ROS : image synthétique, aucun topic publié).
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from teleop_core import Limits, TeleopCore  # noqa: E402

FAKE = os.environ.get("TELEOP_FAKE", "0") == "1"
HOST = os.environ.get("TELEOP_HOST", "127.0.0.1")
PORT = int(os.environ.get("TELEOP_PORT", "8080"))
TOKEN_FILE = os.environ.get("TELEOP_TOKEN_FILE", "/workspace/exports/teleop_agent_token")
TICK_HZ = 20.0

VIEWS = {
    "rgb": "/g1/d435i/color/image_raw",
    "depth": "/g1/d435i/depth/image_raw",
    "overlay": "/g1/d435i/lidar_overlay",
}


def _triplet(name: str, default: tuple) -> tuple:
    raw = os.environ.get(name)
    if not raw:
        return default
    vals = tuple(float(x) for x in raw.split(","))
    if len(vals) != 3:
        raise ValueError(f"{name} doit contenir 3 valeurs")
    return vals


LIMITS = Limits(
    human_max=_triplet("TELEOP_HUMAN_MAX", (0.6, 0.4, 1.0)),
    agent_max=_triplet("TELEOP_AGENT_MAX", (0.3, 0.2, 0.5)),
)

core = TeleopCore(LIMITS)
core_lock = threading.Lock()

UI_TOKEN = secrets.token_urlsafe(24)       # injecté dans la page, jamais écrit sur disque
AGENT_TOKEN = secrets.token_urlsafe(24)    # écrit dans TOKEN_FILE pour g1ctl


# --------------------------------------------------------------------------
# Images : dernière image brute par vue, encodage JPEG à la demande
# --------------------------------------------------------------------------
class Frames:
    def __init__(self):
        self.lock = threading.Lock()
        self.raw = {}      # view -> (seq, array BGR uint8)
        self.stamp = {}    # view -> time.monotonic() de réception
        self.count = {v: 0 for v in VIEWS}

    def put(self, view: str, bgr: np.ndarray):
        with self.lock:
            self.count[view] += 1
            self.raw[view] = (self.count[view], bgr)
            self.stamp[view] = time.monotonic()

    def get(self, view: str):
        with self.lock:
            return self.raw.get(view)

    def age(self, view: str):
        with self.lock:
            t = self.stamp.get(view)
        return None if t is None else time.monotonic() - t


frames = Frames()


def msg_to_bgr(msg, view: str):
    """sensor_msgs/Image -> BGR uint8, sans cv_bridge."""
    h, w = msg.height, msg.width
    enc = msg.encoding.lower()      # la sim publie "16uc1" en minuscules (standard ROS : "16UC1")
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, msg.step)[:, : w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()
    if enc in ("rgba8", "bgra8"):
        img = buf.reshape(h, msg.step)[:, : w * 4].reshape(h, w, 4)
        code = cv2.COLOR_RGBA2BGR if enc == "rgba8" else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(img, code)
    if enc == "mono8":
        img = buf.reshape(h, msg.step)[:, :w]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if enc in ("16uc1", "32fc1"):
        if enc == "16uc1":
            d = np.frombuffer(msg.data, dtype=np.uint16).reshape(h, msg.step // 2)[:, :w].astype(np.float32) / 1000.0
        else:
            d = np.frombuffer(msg.data, dtype=np.float32).reshape(h, msg.step // 4)[:, :w].copy()
        d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
        norm = np.clip(d / 6.0, 0.0, 1.0)             # 0..6 m
        col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        col[d <= 0.0] = 0                              # pas de mesure = noir
        return col
    raise ValueError(f"encodage image non géré : {enc}")


def encode_jpeg(bgr: np.ndarray, quality: int = 80) -> bytes:
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("encodage JPEG impossible")
    return enc.tobytes()


# --------------------------------------------------------------------------
# ROS 2
# --------------------------------------------------------------------------
class RosSide:
    def __init__(self):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_msgs.msg import Bool

        self.rclpy, self.Twist, self.Bool = rclpy, Twist, Bool
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("g1_teleop_web")
        for view, topic in VIEWS.items():
            self.node.create_subscription(
                Image, topic, lambda m, v=view: self._on_image(v, m), qos_profile_sensor_data
            )
        self.pub_cmd = self.node.create_publisher(Twist, "/g1/cmd_vel", 10)
        self.pub_estop = self.node.create_publisher(Bool, "/g1/teleop/estop", 10)
        self.node.create_timer(1.0 / TICK_HZ, self._tick)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()
        self.node.get_logger().info(f"g1_teleop_web prêt, limites humain={LIMITS.human_max} agent={LIMITS.agent_max}")

    def _on_image(self, view, msg):
        try:
            frames.put(view, msg_to_bgr(msg, view))
        except Exception as exc:  # image invalide : on ne casse pas le node
            self.node.get_logger().warn(f"image {view} ignorée : {exc}", throttle_duration_sec=5.0)

    def _tick(self):
        with core_lock:
            vx, vy, wz = core.tick()
            estop = core.s.estop
        t = self.Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.pub_cmd.publish(t)
        self.pub_estop.publish(self.Bool(data=bool(estop)))


def fake_loop():
    """Mode démo sans ROS : image synthétique + tick de la logique de sécurité."""
    t0 = time.monotonic()
    n = 0
    while True:
        with core_lock:
            vx, vy, wz = core.tick()
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = (40, 30, 24)
        x = int(320 + 200 * np.sin((time.monotonic() - t0) * 0.7))
        cv2.circle(img, (x, 240), 40, (80, 200, 255), -1)
        cv2.putText(img, f"DEMO sans ROS  cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f})", (20, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
        frames.put("rgb", img)
        d = img.copy()
        d[:, :, 0] = 255
        frames.put("depth", d)
        frames.put("overlay", img[:, ::-1].copy())
        n += 1
        time.sleep(1.0 / TICK_HZ)


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def _page() -> bytes:
    with open(os.path.join(HERE, "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    return html.replace("__UI_TOKEN__", UI_TOKEN).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "G1Teleop/1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # silencieux, sauf erreurs
        if args and str(args[1]).startswith(("4", "5")):
            sys.stderr.write("[teleop] " + fmt % args + "\n")

    # -- utilitaires
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        allowed = {"127.0.0.1", "localhost", "[::1]", HOST.lower()}
        extra = os.environ.get("TELEOP_ALLOWED_HOSTS", "")
        allowed.update(h.strip().lower() for h in extra.split(",") if h.strip())
        return host in allowed

    def _send(self, code: int, body: bytes, ctype: str = "application/json", extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict):
        self._send(code, json.dumps(obj).encode())

    def _role(self) -> str | None:
        tok = self.headers.get("X-Teleop-Token", "")
        if secrets.compare_digest(tok, UI_TOKEN):
            return "ui"
        if secrets.compare_digest(tok, AGENT_TOKEN):
            return "agent"
        return None

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 4096:
            raise ValueError("corps trop gros")
        return json.loads(self.rfile.read(n) or b"{}")

    # -- GET
    def do_GET(self):
        if not self._host_ok():
            return self._json(403, {"error": "hôte non autorisé"})
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            return self._send(200, _page(), "text/html; charset=utf-8",
                              {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                               "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                               "connect-src 'self'; frame-ancestors 'none'"})
        # les lectures passent aussi par le jeton (le navigateur l'ajoute en paramètre pour <img>)
        tok = self.headers.get("X-Teleop-Token") or (q.get("t") or [""])[0]
        role = "ui" if secrets.compare_digest(tok, UI_TOKEN) else "agent" if secrets.compare_digest(tok, AGENT_TOKEN) else None
        if role is None:
            return self._json(401, {"error": "jeton manquant ou invalide"})
        view = (q.get("view") or ["rgb"])[0]
        if view not in VIEWS:
            return self._json(400, {"error": f"vue inconnue, choisir parmi {list(VIEWS)}"})

        if u.path == "/api/state":
            with core_lock:
                snap = core.snapshot()
            snap["cameras"] = {
                v: {"topic": VIEWS[v], "age_s": frames.age(v)} for v in VIEWS
            }
            snap["role"] = role
            snap["fake"] = FAKE
            return self._json(200, snap)

        if u.path == "/api/snapshot":
            f = frames.get(view)
            if f is None:
                return self._json(503, {"error": f"aucune image reçue sur {VIEWS[view]}"})
            return self._send(200, encode_jpeg(f[1], 85), "image/jpeg")

        if u.path == "/video":
            return self._mjpeg(view)
        return self._json(404, {"error": "inconnu"})

    def _mjpeg(self, view: str):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        last = -1
        try:
            while True:
                f = frames.get(view)
                if f is None or f[0] == last:
                    time.sleep(0.02)
                    continue
                last = f[0]
                jpg = encode_jpeg(f[1], 78)
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                time.sleep(1 / 20)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    # -- POST
    def do_POST(self):
        if not self._host_ok():
            return self._json(403, {"error": "hôte non autorisé"})
        role = self._role()
        if role is None:
            return self._json(401, {"error": "jeton manquant ou invalide"})
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self._json(415, {"error": "Content-Type application/json requis"})
        try:
            body = self._body()
        except Exception as exc:
            return self._json(400, {"error": f"corps invalide : {exc}"})
        path = urlparse(self.path).path

        try:
            with core_lock:
                if path == "/api/control" and role == "ui":
                    core.human_input(body.get("vx", 0), body.get("vy", 0), body.get("wz", 0),
                                     bool(body.get("deadman", False)))
                    if "speed_scale" in body:
                        core.set_speed_scale(body["speed_scale"])
                    return self._json(200, {"ok": True})
                if path == "/api/estop":
                    on = bool(body.get("on", True))
                    ok, msg = core.set_estop(on, by_human=(role == "ui"))
                    return self._json(200 if ok else 403, {"ok": ok, "message": msg})
                if path == "/api/agent/arm" and role == "ui":
                    ok, msg = core.arm_agent(bool(body.get("armed", False)))
                    return self._json(200 if ok else 409, {"ok": ok, "message": msg})
                if path == "/api/agent/command" and role == "agent":
                    ok, msg, applied = core.agent_command(
                        body.get("vx", 0), body.get("vy", 0), body.get("wz", 0), body.get("duration", 1.0))
                    return self._json(200 if ok else 409, {"ok": ok, "message": msg, "applied": applied})
                if path == "/api/agent/stop" and role == "agent":
                    core.agent_stop()
                    return self._json(200, {"ok": True})
        except (TypeError, ValueError) as exc:
            return self._json(400, {"error": f"paramètre invalide : {exc}"})
        return self._json(403 if role else 404, {"error": "route interdite pour ce jeton ou inconnue"})


def write_agent_token():
    try:
        os.makedirs(os.path.dirname(TOKEN_FILE), exist_ok=True)
        fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(AGENT_TOKEN + "\n")
        print(f"[teleop] jeton agent écrit dans {TOKEN_FILE}", flush=True)
    except OSError as exc:
        print(f"[teleop] ATTENTION : jeton agent non écrit ({exc}). "
              f"Le CLI g1ctl ne pourra pas s'authentifier.", flush=True)


def main():
    write_agent_token()
    if FAKE:
        threading.Thread(target=fake_loop, daemon=True).start()
        print("[teleop] MODE DÉMO (TELEOP_FAKE=1) : aucun topic ROS 2 publié", flush=True)
    else:
        RosSide()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    print(f"[teleop] interface : http://{HOST}:{PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # dernier message : zéro + estop levé n'est PAS republié ; le timer s'arrête avec le process,
        # les consommateurs détectent l'absence de message (watchdog 0,5 s) et s'arrêtent.
        srv.server_close()


if __name__ == "__main__":
    main()
