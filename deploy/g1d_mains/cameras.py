"""Fenêtre des caméras du G1-D : tête + poignet gauche + poignet droit. LECTURE SEULE, processus séparé.

    python -m g1d_mains.cameras                     # robot : service d'images du PC2 (192.168.123.164)
    python -m g1d_mains.cameras --hote 127.0.0.1    # simulateur (simulateur_dds --cameras) ou mire de test
    python -m g1d_mains --mode reel --interface eth0 --cameras   # ouverte par le lanceur, avec la téléop

Protocole du service d'images d'Unitree (teleimager 2.0 et 2.1, utilisé par xr_teleoperate) :
- configuration : requête ZMQ REQ « GET_DATA » sur le port 60000, réponse JSON {"camera": {nom: {...}}} ;
- images : un abonnement ZMQ SUB par caméra ; chaque message est une image JPEG.
Ce programme ne publie rien vers le robot et ne parle pas DDS : il ne peut rien faire bouger. Il tourne dans
son propre processus, pour ne jamais ralentir le fil qui publie `rt/lowcmd`.
Touches dans la fenêtre : q ou Échap ferment la fenêtre (la téléop continue).
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from g1d_mains.config import Config, charger

ORDRE = ("head_camera", "left_wrist_camera", "right_wrist_camera")
TITRES = {"head_camera": "tete", "left_wrist_camera": "poignet gauche", "right_wrist_camera": "poignet droit"}
TITRE_FENETRE = "G1-D cameras (lecture seule)"


@dataclass(frozen=True)
class Flux:
    """Une caméra à afficher."""

    nom: str
    port: int
    forme: tuple[int, int] | None = None  # (hauteur, largeur) annoncée par le serveur
    binoculaire: bool = False


def _module_zmq() -> Any:
    try:
        import zmq  # noqa: PLC0415 - import tardif : seulement pour les caméras
    except ImportError as e:
        raise RuntimeError("pyzmq introuvable : pip install pyzmq (voir requirements.txt)") from e
    return zmq


# ---------------------------------------------------------------------------------------------------
# Configuration annoncée par le service d'images
# ---------------------------------------------------------------------------------------------------


def flux_depuis_config(config: dict[str, Any] | None, defauts: dict[str, int]) -> tuple[list[Flux], str]:
    """Traduit la config du service (teleimager 2.0 : zmq_port ; 2.1 : color_zmq_port) en flux.

    Rend les flux dans l'ordre tête, poignet gauche, poignet droit (puis les autres), et leur origine.
    Sans config, utilise les ports par défaut.
    """
    if not config:
        return [Flux(nom, int(port)) for nom, port in defauts.items()], "ports par défaut (config non reçue)"
    cameras = config.get("camera", config)
    flux = []
    for nom, c in cameras.items():
        if not isinstance(c, dict):
            continue
        actif = c.get("enable_color_zmq", c.get("enable_zmq", False))
        port = c.get("color_zmq_port", c.get("zmq_port"))
        if not actif or port is None:
            continue
        forme = c.get("image_shape")
        forme = (
            (int(forme[0]), int(forme[1])) if isinstance(forme, (list, tuple)) and len(forme) == 2 else None
        )
        flux.append(Flux(nom, int(port), forme, bool(c.get("binocular", False))))
    flux.sort(key=lambda f: (ORDRE.index(f.nom) if f.nom in ORDRE else len(ORDRE), f.nom))
    return flux, "config du service d'images"


def lire_config(hote: str, port: int, delai_s: float) -> dict[str, Any] | None:
    """Demande la config des caméras (« GET_DATA »). Rend None si le service ne répond pas dans le délai."""
    zmq = _module_zmq()
    contexte = zmq.Context.instance()
    sock = contexte.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    try:
        sock.connect(f"tcp://{hote}:{port}")
        sock.send(b"GET_DATA")
        if sock.poll(int(delai_s * 1000), zmq.POLLIN):
            return sock.recv_json()
        return None
    except Exception as e:  # noqa: BLE001 - écrit, puis on continue avec les ports par défaut
        print(f"[CAMERAS] config illisible sur {hote}:{port} : {e!r}", flush=True)
        return None
    finally:
        sock.close()


# ---------------------------------------------------------------------------------------------------
# Réception
# ---------------------------------------------------------------------------------------------------


class AbonneCamera(threading.Thread):
    """Reçoit le flux JPEG d'une caméra ; ne garde que la dernière image."""

    def __init__(self, hote: str, flux: Flux, contexte: Any = None) -> None:
        """Le fil démarre avec `start()` et s'arrête avec `arreter()`."""
        super().__init__(name=f"camera-{flux.nom}", daemon=True)
        self.hote = hote
        self.flux = flux
        self._zmq = _module_zmq()
        self._contexte = contexte or self._zmq.Context.instance()
        self._verrou = threading.Lock()
        self._jpeg: bytes | None = None
        self._t = 0.0
        self.numero = 0  # nombre d'images reçues
        self._instants: list[float] = []
        self._arret = threading.Event()
        self.n_erreurs = 0

    def run(self) -> None:
        """Boucle de réception (abonnement ZMQ SUB, dernière image seulement)."""
        zmq = self._zmq
        sock = self._contexte.socket(zmq.SUB)
        sock.setsockopt(zmq.CONFLATE, 1)
        sock.setsockopt(zmq.RCVHWM, 1)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.hote}:{self.flux.port}")
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        try:
            while not self._arret.is_set():
                try:
                    if not sock.poll(100, zmq.POLLIN):
                        continue
                    donnees = sock.recv()
                except Exception as e:  # noqa: BLE001 - écrit, compté, on continue
                    self.n_erreurs += 1
                    if self.n_erreurs == 1 or self.n_erreurs % 100 == 0:
                        print(
                            f"[CAMERAS] {self.flux.nom} : erreur de réception n°{self.n_erreurs} : {e!r}",
                            flush=True,
                        )
                    time.sleep(0.1)
                    continue
                maintenant = time.monotonic()
                with self._verrou:
                    self._jpeg, self._t = bytes(donnees), maintenant
                    self.numero += 1
                    self._instants = [t for t in self._instants if maintenant - t < 2.0] + [maintenant]
        finally:
            sock.close()

    def derniere(self) -> tuple[bytes | None, int, float, float]:
        """(jpeg, numéro, âge en s, images par seconde)."""
        maintenant = time.monotonic()
        with self._verrou:
            recents = [t for t in self._instants if maintenant - t < 2.0]
            fps = (len(recents) - 1) / (recents[-1] - recents[0]) if len(recents) > 1 else 0.0
            age = maintenant - self._t if self._jpeg is not None else float("inf")
            return self._jpeg, self.numero, age, fps

    def arreter(self) -> None:
        """Demande l'arrêt du fil."""
        self._arret.set()


# ---------------------------------------------------------------------------------------------------
# Affichage (fonctions pures : testables sans écran)
# ---------------------------------------------------------------------------------------------------


def decoder_jpeg(jpeg: bytes | None) -> np.ndarray | None:
    """JPEG -> image BGR, ou None si illisible."""
    if not jpeg:
        return None
    import cv2  # noqa: PLC0415

    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    return image if image is not None and image.size else None


def _vignette(
    image: np.ndarray | None, largeur: int, hauteur: int, titre: str, etat: str, alerte: bool
) -> np.ndarray:
    import cv2  # noqa: PLC0415

    fond = np.full((hauteur, largeur, 3), 40, dtype=np.uint8)
    if image is not None:
        h, w = image.shape[:2]
        echelle = min(largeur / w, hauteur / h)
        nw, nh = max(1, int(w * echelle)), max(1, int(h * echelle))
        x0, y0 = (largeur - nw) // 2, (hauteur - nh) // 2
        fond[y0 : y0 + nh, x0 : x0 + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        if alerte:
            fond = (fond * 0.4).astype(np.uint8)
    couleur = (0, 0, 255) if alerte else (255, 255, 255)
    cv2.rectangle(fond, (0, 0), (largeur, 26), (0, 0, 0), -1)
    cv2.putText(fond, f"{titre} - {etat}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, couleur, 1, cv2.LINE_AA)
    if alerte:
        texte = "PAS D'IMAGE" if image is None else "IMAGE FIGEE"
        taille = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        cv2.putText(
            fond,
            texte,
            ((largeur - taille[0]) // 2, hauteur // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(fond, (0, 0), (largeur - 1, hauteur - 1), (90, 90, 90), 1)
    return fond


def composer_mosaique(
    vues: dict[str, tuple[np.ndarray | None, float, float]], largeur: int, perime_s: float
) -> np.ndarray:
    """Mosaïque : la tête en haut sur toute la largeur, les deux poignets côte à côte en dessous.

    `vues` : nom -> (image BGR ou None, âge en s, images par seconde). Les autres caméras éventuelles
    s'ajoutent en dessous, par paires.
    """
    largeur = max(320, int(largeur))
    hauteur_tete = largeur * 3 // 8  # format 8:3 (stéréo côte à côte 1280x480)
    demi = largeur // 2
    hauteur_poignet = demi * 3 // 4  # format 4:3
    lignes = []

    def vignette(nom: str, lg: int, ht: int) -> np.ndarray:
        image, age, fps = vues.get(nom, (None, float("inf"), 0.0))
        alerte = image is None or age > perime_s
        etat = (
            f"{fps:4.1f} img/s"
            if not alerte
            else ("aucune image" if image is None else f"figee depuis {age:.1f} s")
        )
        return _vignette(image, lg, ht, TITRES.get(nom, nom), etat, alerte)

    lignes.append(vignette("head_camera", largeur, hauteur_tete))
    autres = ["left_wrist_camera", "right_wrist_camera"] + [n for n in vues if n not in ORDRE]
    for k in range(0, len(autres), 2):
        paire = autres[k : k + 2]
        cases = [vignette(n, demi, hauteur_poignet) for n in paire]
        if len(cases) == 1:
            cases.append(np.full((hauteur_poignet, demi, 3), 40, dtype=np.uint8))
        lignes.append(np.hstack(cases))
    largeur_max = max(ligne.shape[1] for ligne in lignes)
    lignes = [np.pad(ligne, ((0, 0), (0, largeur_max - ligne.shape[1]), (0, 0))) for ligne in lignes]
    return np.vstack(lignes)


# ---------------------------------------------------------------------------------------------------
# Programme
# ---------------------------------------------------------------------------------------------------


def executer(hote: str, cfg: Config, sans_config: bool = False, duree_s: float | None = None) -> int:
    """Ouvre la fenêtre et l'actualise jusqu'à q / Échap / fermeture, ou `duree_s`."""
    import cv2  # noqa: PLC0415

    c = cfg["cameras"]
    defauts = {nom: int(port) for nom, port in c["flux"].items()}
    config = None if sans_config else lire_config(hote, int(c["port_config"]), float(c["delai_config_s"]))
    flux, origine = flux_depuis_config(config, defauts)
    print(f"[CAMERAS] {hote} : {origine} : " + ", ".join(f"{f.nom}:{f.port}" for f in flux), flush=True)
    if not flux:
        print("[CAMERAS] aucune caméra active annoncée par le service", flush=True)
        return 1
    abonnes = {f.nom: AbonneCamera(hote, f) for f in flux}
    for a in abonnes.values():
        a.start()
    cv2.namedWindow(TITRE_FENETRE, cv2.WINDOW_NORMAL)
    images: dict[str, np.ndarray | None] = {nom: None for nom in abonnes}
    numeros = {nom: -1 for nom in abonnes}
    perime_s = float(c["perime_s"])
    debut = time.monotonic()
    try:
        while duree_s is None or time.monotonic() - debut < duree_s:
            vues = {}
            for nom, a in abonnes.items():
                jpeg, numero, age, fps = a.derniere()
                if numero != numeros[nom]:  # ne décode que les nouvelles images
                    numeros[nom] = numero
                    images[nom] = decoder_jpeg(jpeg)
                vues[nom] = (images[nom], age, fps)
            cv2.imshow(TITRE_FENETRE, composer_mosaique(vues, int(c["largeur_fenetre"]), perime_s))
            touche = cv2.waitKey(30) & 0xFF
            if touche in (ord("q"), 27):
                break
            if cv2.getWindowProperty(TITRE_FENETRE, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        for a in abonnes.values():
            a.arreter()
        for a in abonnes.values():
            a.join(timeout=0.5)
        cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée : `python -m g1d_mains.cameras`."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--hote", default=None, help="adresse du service d'images (défaut : cameras.hote_robot du YAML)"
    )
    p.add_argument(
        "--sans-config", action="store_true", help="ne pas interroger le service : ports par défaut"
    )
    p.add_argument("--duree", type=float, default=None, help="ferme la fenêtre après N secondes")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    cfg = charger(a.config)
    hote = a.hote or str(cfg["cameras"]["hote_robot"])
    try:
        return executer(hote, cfg, sans_config=a.sans_config, duree_s=a.duree)
    except RuntimeError as e:
        print(f"[CAMERAS] {e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
