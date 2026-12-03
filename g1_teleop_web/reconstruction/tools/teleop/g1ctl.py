#!/usr/bin/env python3
"""
g1ctl — pilotage du G1 en ligne de commande, pensé pour un agent (Mistral Vibe).

Le CLI ne parle QU'au serveur de téléopération, qui applique les plafonds de
vitesse, la durée max par ordre, la priorité de l'opérateur et l'arrêt d'urgence.
Aucune option ne permet de contourner ces garde-fous.

  g1ctl status                          état complet (JSON)
  g1ctl snapshot [--view rgb|depth|overlay] [-o fichier.jpg]
  g1ctl move --vx 0.2 [--vy 0] [--wz 0] [--duration 1.5]
  g1ctl forward|back [--speed 0.2] [--duration 1.5]
  g1ctl turn left|right [--rate 0.4] [--duration 1.5]
  g1ctl stop                            arrête le mouvement de l'agent
  g1ctl estop                           arrêt d'urgence (levée par l'opérateur seulement)

Code de sortie : 0 accepté, 2 refusé par le serveur (message sur stderr), 3 serveur injoignable.
Vitesses : vx avant m/s, vy gauche m/s, wz lacet anti-horaire rad/s.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("TELEOP_URL", "http://127.0.0.1:8080").rstrip("/")
DEFAULT_TOKEN_FILES = [
    os.environ.get("TELEOP_TOKEN_FILE", ""),
    os.path.join(HERE, "..", "..", "exports", "teleop_agent_token"),
    "/workspace/exports/teleop_agent_token",
]


def load_token() -> str:
    if os.environ.get("TELEOP_AGENT_TOKEN"):
        return os.environ["TELEOP_AGENT_TOKEN"].strip()
    for p in DEFAULT_TOKEN_FILES:
        if p and os.path.isfile(p):
            with open(p) as f:
                return f.read().strip()
    sys.exit("jeton agent introuvable : démarrer le serveur (docker compose up teleop) "
             "ou définir TELEOP_AGENT_TOKEN / TELEOP_TOKEN_FILE")


def call(method: str, path: str, body: dict | None = None, raw: bool = False):
    req = urllib.request.Request(
        URL + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"X-Teleop-Token": load_token(), "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            data = r.read()
            return data if raw else json.loads(data)
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read())
        except Exception:
            payload = {}
        msg = payload.get("message") or payload.get("error") or f"HTTP {e.code}"
        print(f"REFUSÉ : {msg}", file=sys.stderr)
        sys.exit(2)
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        print(f"serveur injoignable ({URL}) : {e}", file=sys.stderr)
        sys.exit(3)


def move(vx, vy, wz, duration):
    r = call("POST", "/api/agent/command", {"vx": vx, "vy": vy, "wz": wz, "duration": duration})
    print(json.dumps(r))


def main():
    ap = argparse.ArgumentParser(prog="g1ctl", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    s = sub.add_parser("snapshot")
    s.add_argument("--view", default="rgb", choices=["rgb", "depth", "overlay"])
    s.add_argument("-o", "--out", default="g1_snapshot.jpg")

    m = sub.add_parser("move")
    m.add_argument("--vx", type=float, default=0.0)
    m.add_argument("--vy", type=float, default=0.0)
    m.add_argument("--wz", type=float, default=0.0)
    m.add_argument("--duration", type=float, default=1.0)

    for name in ("forward", "back"):
        f = sub.add_parser(name)
        f.add_argument("--speed", type=float, default=0.2)
        f.add_argument("--duration", type=float, default=1.5)

    t = sub.add_parser("turn")
    t.add_argument("direction", choices=["left", "right"])
    t.add_argument("--rate", type=float, default=0.4)
    t.add_argument("--duration", type=float, default=1.5)

    sub.add_parser("stop")
    sub.add_parser("estop")
    a = ap.parse_args()

    if a.cmd == "status":
        print(json.dumps(call("GET", "/api/state"), indent=2))
    elif a.cmd == "snapshot":
        data = call("GET", f"/api/snapshot?view={a.view}", raw=True)
        with open(a.out, "wb") as f:
            f.write(data)
        print(os.path.abspath(a.out))
    elif a.cmd == "move":
        move(a.vx, a.vy, a.wz, a.duration)
    elif a.cmd == "forward":
        move(abs(a.speed), 0.0, 0.0, a.duration)
    elif a.cmd == "back":
        move(-abs(a.speed), 0.0, 0.0, a.duration)
    elif a.cmd == "turn":
        sign = 1.0 if a.direction == "left" else -1.0
        move(0.0, 0.0, sign * abs(a.rate), a.duration)
    elif a.cmd == "stop":
        print(json.dumps(call("POST", "/api/agent/stop", {})))
    elif a.cmd == "estop":
        print(json.dumps(call("POST", "/api/estop", {"on": True})))


if __name__ == "__main__":
    main()
