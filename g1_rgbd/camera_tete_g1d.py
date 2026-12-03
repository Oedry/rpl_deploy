"""Lit la caméra de tête du G1-D (RealSense D435i) depuis votre PC : l'image couleur et la profondeur.

Le robot diffuse déjà ces images en continu. Ce script ne fait que les recevoir : il n'envoie rien au robot et
n'installe rien dessus.

Dépendances : pip install pyzmq opencv-python numpy

Exemples :
    python camera_tete_g1d.py                  # une fenêtre couleur + profondeur ; q pour quitter
    python camera_tete_g1d.py --sans-fenetre   # n'affiche que la cadence et la distance au centre
"""

import argparse
import time

import cv2
import numpy as np
import zmq

ROBOT = "192.168.123.164"  # l'ordinateur du robot qui diffuse la caméra
PORT_COULEUR = 55555  # JPEG, 848 x 480
PORT_PROFONDEUR = 55565  # PNG 16 bits, en millimètres, alignée sur l'image couleur
DELAI_MS = 2000

# Paramètres optiques de CE module (848 x 480, sans distorsion), pour passer d'un pixel à un point 3D.
FX, FY, CX, CY = 607.76, 607.36, 429.70, 244.42


def abonner(ctx: zmq.Context, hote: str, port: int) -> zmq.Socket:
    """Rend une socket abonnée à un flux du robot, qui ne garde que la dernière image reçue.

    Args:
        ctx: Le contexte ZMQ du programme.
        hote: L'adresse de l'ordinateur du robot.
        port: Le port du flux.

    Returns:
        La socket, prête à recevoir.
    """
    s = ctx.socket(zmq.SUB)
    s.setsockopt(zmq.SUBSCRIBE, b"")  # tout recevoir : le flux n'a pas de sujet
    s.setsockopt(zmq.CONFLATE, 1)  # garder seulement la dernière image : jamais de retard qui s'accumule
    s.setsockopt(zmq.RCVTIMEO, DELAI_MS)
    s.connect(f"tcp://{hote}:{port}")
    return s


def lire(couleur: zmq.Socket, profondeur: zmq.Socket) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Rend la dernière image couleur (BGR) et la dernière profondeur (uint16, mm), ou None pour chacune.

    Les deux images sont envoyées séparément : elles ne sont pas prises exactement au même instant.

    Args:
        couleur: La socket du flux couleur.
        profondeur: La socket du flux de profondeur.

    Returns:
        Le couple (image BGR, profondeur en mm) ; None pour une image qui n'est pas arrivée dans le délai.
    """
    try:
        jpg = couleur.recv()
    except zmq.Again:
        return None, None
    bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    try:
        png = profondeur.recv(flags=zmq.NOBLOCK)
        depth_mm = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    except zmq.Again:
        depth_mm = None
    return bgr, depth_mm


def point_3d(u: int, v: int, z_mm: float) -> tuple[float, float, float]:
    """Rend le point 3D (m) vu au pixel (u, v), dans le repère de la caméra : x à droite, y en bas, z devant.

    Args:
        u: La colonne du pixel.
        v: La ligne du pixel.
        z_mm: La profondeur lue à ce pixel, en millimètres.

    Returns:
        Le point (x, y, z) en mètres.
    """
    z = z_mm / 1000.0
    return (u - CX) * z / FX, (v - CY) * z / FY, z


def afficher(bgr: np.ndarray, depth_mm: np.ndarray | None) -> bool:
    """Montre la couleur et la profondeur côte à côte ; rend False quand on appuie sur q."""
    vue = bgr
    if depth_mm is not None:
        gris = cv2.convertScaleAbs(depth_mm, alpha=255.0 / 3000.0)  # 0 à 3 m -> 0 à 255
        fausse_couleur = cv2.applyColorMap(gris, cv2.COLORMAP_JET)
        vue = np.hstack([bgr, cv2.resize(fausse_couleur, (bgr.shape[1], bgr.shape[0]))])
    cv2.imshow("camera de tete G1-D (q pour quitter)", vue)
    return cv2.waitKey(1) & 0xFF != ord("q")


def main() -> None:
    """Reçoit les images jusqu'à Ctrl-C (ou q), en affichant la cadence toutes les 2 s."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", default=ROBOT, help="adresse de l'ordinateur du robot")
    p.add_argument("--sans-fenetre", action="store_true", help="n'ouvre pas de fenêtre")
    a = p.parse_args()

    ctx = zmq.Context()
    couleur = abonner(ctx, a.robot, PORT_COULEUR)
    profondeur = abonner(ctx, a.robot, PORT_PROFONDEUR)
    n, t0 = 0, time.monotonic()
    try:
        while True:
            bgr, depth_mm = lire(couleur, profondeur)
            if bgr is None:
                print(f"Aucune image depuis {DELAI_MS / 1000:.0f} s : câble, IP du PC, robot ?", flush=True)
                continue
            n += 1
            dt = time.monotonic() - t0
            if dt >= 2.0:
                h, w = bgr.shape[:2]
                centre = "pas de profondeur reçue"
                if depth_mm is not None and depth_mm[h // 2, w // 2] > 0:
                    x, y, z = point_3d(w // 2, h // 2, float(depth_mm[h // 2, w // 2]))
                    centre = f"point au centre de l'image : x={x:+.3f} y={y:+.3f} z={z:.3f} m"
                print(f"{n / dt:.1f} images/s, {w}x{h} ; {centre}", flush=True)
                n, t0 = 0, time.monotonic()
            if not a.sans_fenetre and not afficher(bgr, depth_mm):
                break
    except KeyboardInterrupt:
        pass
    finally:
        couleur.close(linger=0)
        profondeur.close(linger=0)
        ctx.term()
        if not a.sans_fenetre:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
