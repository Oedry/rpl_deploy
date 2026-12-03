"""Service d'images de test, au protocole du service d'Unitree (teleimager) : SANS ROBOT, sur cette machine.

    python -m g1d_mains.serveur_cameras          # mire animée sur les 3 caméras, 127.0.0.1
    python -m g1d_mains.cameras --hote 127.0.0.1 # dans un autre terminal : la fenêtre doit afficher la mire

Sert aussi au simulateur (`python -m g1d_mains.simulateur_dds --cameras`), qui y publie les vues MuJoCo.
N'écoute que sur 127.0.0.1 par défaut : rien ne sort de la machine.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from typing import Any

import numpy as np

from g1d_mains.cameras import _module_zmq
from g1d_mains.config import charger


def config_service(cameras: dict[str, int], hauteur: int, largeur: int, fps: float) -> dict[str, Any]:
    """Config JSON annoncée, lisible par teleimager 2.0 (zmq_port) comme 2.1 (color_zmq_port)."""
    return {
        "camera": {
            nom: {
                "enable_zmq": True,
                "zmq_port": port,
                "enable_color_zmq": True,
                "color_zmq_port": port,
                "enable_webrtc": False,
                "image_shape": [hauteur, largeur],
                "binocular": False,
                "fps": fps,
                "type": "simulation",
            }
            for nom, port in cameras.items()
        }
    }


def encoder_jpeg(bgr: np.ndarray, qualite: int = 80) -> bytes:
    """Image BGR -> JPEG."""
    import cv2  # noqa: PLC0415

    ok, donnees = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), qualite])
    if not ok:
        raise RuntimeError("encodage JPEG impossible")
    return donnees.tobytes()


def mire(nom: str, t: float, hauteur: int, largeur: int) -> np.ndarray:
    """Image de test animée : dégradé, barre qui défile, nom de la caméra et horloge."""
    import cv2  # noqa: PLC0415

    x, y = np.meshgrid(
        np.linspace(0, 255, largeur, dtype=np.float32), np.linspace(0, 255, hauteur, dtype=np.float32)
    )
    teinte = {"head_camera": (1.0, 0.6, 0.2), "left_wrist_camera": (0.2, 1.0, 0.4)}.get(nom, (0.4, 0.4, 1.0))
    image = np.stack([x * teinte[0] + y * 0.2, y * teinte[1], x[:, ::-1] * teinte[2]], axis=2)
    image = np.clip(image, 0, 255).astype(np.uint8)
    xb = int((0.5 + 0.5 * math.sin(2 * math.pi * 0.25 * t)) * (largeur - 20))
    image[:, xb : xb + 20] = 255
    cv2.putText(image, nom, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(image, f"t = {t:6.1f} s", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return image


class ServeurImages:
    """Publie une image JPEG par message ZMQ PUB et par caméra ; répond « GET_DATA » par la config JSON."""

    def __init__(self, cameras: dict[str, int], config: dict[str, Any], hote: str, port_config: int) -> None:
        """Ouvre les sockets (liaison sur `hote`)."""
        zmq = self._zmq = _module_zmq()
        self._contexte = zmq.Context.instance()
        self._pubs = {}
        for nom, port in cameras.items():
            pub = self._contexte.socket(zmq.PUB)
            pub.setsockopt(zmq.SNDHWM, 1)
            pub.setsockopt(zmq.LINGER, 0)
            pub.bind(f"tcp://{hote}:{port}")
            self._pubs[nom] = pub
        self._config = json.dumps(config).encode()
        self._rep = self._contexte.socket(zmq.REP)
        self._rep.setsockopt(zmq.LINGER, 0)
        self._rep.bind(f"tcp://{hote}:{port_config}")
        self._arret = threading.Event()
        self._fil = threading.Thread(target=self._repondre, name="config-cameras", daemon=True)
        self._fil.start()
        self.n_publiees = 0

    def _repondre(self) -> None:
        while not self._arret.is_set():
            try:
                if self._rep.poll(100, self._zmq.POLLIN):
                    self._rep.recv()
                    self._rep.send(self._config)
            except Exception as e:  # noqa: BLE001 - écrit, on continue
                print(f"[SERVEUR-CAMERAS] config : {e!r}", flush=True)
                time.sleep(0.1)

    def publier(self, nom: str, bgr: np.ndarray) -> None:
        """Publie une image (sans bloquer : une image en retard est simplement perdue)."""
        try:
            self._pubs[nom].send(encoder_jpeg(bgr), self._zmq.NOBLOCK)
            self.n_publiees += 1
        except self._zmq.Again:
            pass

    def fermer(self) -> None:
        """Ferme les sockets."""
        self._arret.set()
        self._fil.join(timeout=0.5)
        for sock in [*self._pubs.values(), self._rep]:
            sock.close()


def depuis_config(cfg: Any, hote: str | None = None) -> ServeurImages:
    """Serveur aux ports et dimensions du YAML (section cameras)."""
    c = cfg["cameras"]
    cameras = {nom: int(port) for nom, port in c["flux"].items()}
    s = c["sim"]
    config = config_service(cameras, int(s["hauteur"]), int(s["largeur"]), float(s["fps"]))
    return ServeurImages(cameras, config, hote or str(c["hote_sim"]), int(c["port_config"]))


def main(argv: list[str] | None = None) -> int:
    """Mire animée sur les caméras du YAML, jusqu'à Ctrl-C."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--duree", type=float, default=None)
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    cfg = charger(a.config)
    serveur = depuis_config(cfg)
    s = cfg["cameras"]["sim"]
    periode = 1.0 / float(s["fps"])
    print(f"[SERVEUR-CAMERAS] mire sur {cfg['cameras']['hote_sim']} (Ctrl-C pour quitter)", flush=True)
    debut = time.monotonic()
    try:
        while a.duree is None or time.monotonic() - debut < a.duree:
            t = time.monotonic() - debut
            for nom in cfg["cameras"]["flux"]:
                serveur.publier(nom, mire(nom, t, int(s["hauteur"]), int(s["largeur"])))
            time.sleep(periode)
    except KeyboardInterrupt:
        pass
    finally:
        serveur.fermer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
