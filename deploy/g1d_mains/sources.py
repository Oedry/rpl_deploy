"""Sources de mains : Leap Motion par ROS 2 (le seul contrôleur Leap du dépôt) et source synthétique de test.

Contrat des topics (publiés par `deploy/deploy_mujoco/leap_ros_publisher.py`, ROS_DOMAIN_ID=42) :
- `/leap_motion/{left,right}/wrist_pose` (PoseStamped) : orientation de la paume, repère capteur ;
- `/leap_motion/{left,right}/fingers` (PoseArray, 5 poses) : bouts des doigts, repère du poignet, pouce en 0.
Le publieur n'envoie que des trames nouvelles, horodatées à la capture : une main qui disparaît cesse d'être
publiée, et sa fraîcheur se juge à l'instant de réception.
"""

from __future__ import annotations

import math
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from g1d_mains.mapping import ecart_pouce_doigts, matrice_main_robot

TOPICS = {
    cote: {"poignet": f"/leap_motion/{cote}/wrist_pose", "doigts": f"/leap_motion/{cote}/fingers"}
    for cote in ("left", "right")
}


@dataclass(frozen=True)
class Echantillon:
    """Une main vue récemment."""

    r_main: np.ndarray  # repère de la main dans le repère robot
    ecart_m: float | None  # écart pouce-doigts ; None si les doigts ne sont pas frais
    age_s: float


class SourceMains(Protocol):
    """Ce que la téléop attend d'une source."""

    def echantillon(self, cote: str, perime_s: float) -> Echantillon | None:
        """Dernière mesure de la main `cote`, ou None si elle est plus vieille que `perime_s`."""

    def fermer(self) -> None:
        """Libère les ressources."""


class LeapROS:
    """Abonné ROS 2 aux quatre topics Leap. Ne calcule rien d'autre que le repère de la main et l'écart."""

    def __init__(self) -> None:
        """Crée le nœud et son fil. Requiert rclpy et geometry_msgs (environnement ROS 2 sourcé)."""
        import rclpy  # noqa: PLC0415 - import tardif : ROS n'est requis qu'avec la source Leap
        from geometry_msgs.msg import PoseArray, PoseStamped  # noqa: PLC0415
        from rclpy.executors import SingleThreadedExecutor  # noqa: PLC0415
        from rclpy.qos import qos_profile_sensor_data  # noqa: PLC0415

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.noeud = rclpy.create_node("g1d_mains_leap")
        self._verrou = threading.Lock()
        self._poignet: dict[str, tuple[tuple[float, float, float, float], float, float] | None] = {
            "left": None,
            "right": None,
        }
        self._doigts: dict[str, tuple[list[tuple[float, float, float]], float, float] | None] = {
            "left": None,
            "right": None,
        }
        self.n_doublons = 0
        self.n_erreurs = 0
        for cote, t in TOPICS.items():
            self.noeud.create_subscription(
                PoseStamped,
                t["poignet"],
                lambda msg, c=cote: self._sur_poignet(c, msg),
                qos_profile_sensor_data,
            )
            self.noeud.create_subscription(
                PoseArray, t["doigts"], lambda msg, c=cote: self._sur_doigts(c, msg), qos_profile_sensor_data
            )
        self._executeur = SingleThreadedExecutor()
        self._executeur.add_node(self.noeud)
        self._arret = threading.Event()
        self._fil = threading.Thread(target=self._tourner, name="leap-ros", daemon=True)
        self._fil.start()
        print("[LEAP] écoute /leap_motion/{left,right}/{wrist_pose,fingers}", flush=True)

    @staticmethod
    def _horodatage(msg: Any) -> float:
        return float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)

    def _nouveau(self, precedent: tuple | None, stamp: float) -> bool:
        if precedent is not None and stamp <= precedent[2]:
            self.n_doublons += 1
            if self.n_doublons == 1:
                print("[LEAP] trame déjà reçue ou plus ancienne ignorée (publieur qui répète ?)", flush=True)
            return False
        return True

    def _sur_poignet(self, cote: str, msg: Any) -> None:
        o = msg.pose.orientation
        stamp = self._horodatage(msg)
        with self._verrou:
            if self._nouveau(self._poignet[cote], stamp):
                self._poignet[cote] = (
                    (float(o.x), float(o.y), float(o.z), float(o.w)),
                    time.monotonic(),
                    stamp,
                )

    def _sur_doigts(self, cote: str, msg: Any) -> None:
        if len(msg.poses) < 5:
            return
        stamp = self._horodatage(msg)
        bouts = [(float(p.position.x), float(p.position.y), float(p.position.z)) for p in msg.poses[:5]]
        with self._verrou:
            if self._nouveau(self._doigts[cote], stamp):
                self._doigts[cote] = (bouts, time.monotonic(), stamp)

    def _tourner(self) -> None:
        while not self._arret.is_set() and self._rclpy.ok():
            try:
                self._executeur.spin_once(timeout_sec=0.02)
            except Exception:  # noqa: BLE001 - écrit, puis on continue d'écouter
                self.n_erreurs += 1
                if self.n_erreurs == 1 or self.n_erreurs % 100 == 0:
                    print(
                        f"[LEAP] ERREUR n°{self.n_erreurs} dans l'exécuteur ROS :\n{traceback.format_exc()}",
                        flush=True,
                    )
                time.sleep(0.01)

    def echantillon(self, cote: str, perime_s: float) -> Echantillon | None:
        """Dernière mesure fraîche de la main `cote`."""
        maintenant = time.monotonic()
        with self._verrou:
            poignet, doigts = self._poignet[cote], self._doigts[cote]
        if poignet is None or maintenant - poignet[1] > perime_s:
            return None
        try:
            r = matrice_main_robot(poignet[0], cote)
        except ValueError as e:
            self.n_erreurs += 1
            print(f"[LEAP] orientation {cote} rejetée : {e}", flush=True)
            return None
        ecart = None
        if doigts is not None and maintenant - doigts[1] <= perime_s:
            ecart = ecart_pouce_doigts(doigts[0])
        return Echantillon(r, ecart, maintenant - poignet[1])

    def fermer(self) -> None:
        """Arrête le fil et détruit le nœud."""
        self._arret.set()
        self._fil.join(timeout=0.5)
        self._executeur.remove_node(self.noeud)
        self._executeur.shutdown()
        self.noeud.destroy_node()


def _rot(axe: int, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axe == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axe == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class SourceSynthetique:
    """Mains simulées, pour la SIMULATION uniquement : mouvements connus d'avance, pour vérifier la chaîne.

    Chaque poignet suit Rx(roll).Ry(pitch).Rz(yaw) autour d'une pose neutre quelconque ; l'écart pouce-doigts
    oscille entre 2 et 12 cm. La main gauche disparaît entre `perte[0]` et `perte[1]` secondes.
    """

    AMPLITUDES = (0.6, 0.5, 0.5)
    FREQUENCES_HZ = (0.20, 0.13, 0.17)

    def __init__(self, perte: tuple[float, float] = (12.0, 13.5), debut_s: float = 2.0) -> None:
        """`debut_s` : délai avant le premier mouvement (main immobile au neutre)."""
        self.t0 = time.monotonic()
        self.perte = perte
        self.debut_s = debut_s
        self.r0 = _rot(2, 0.4) @ _rot(1, -0.3) @ _rot(0, 0.2)

    def angles(self, t: float) -> tuple[float, float, float]:
        """Rotation attendue (roll, pitch, yaw) de la main à l'instant `t` depuis le début."""
        u = max(0.0, t - self.debut_s)
        return tuple(
            a * math.sin(2 * math.pi * f * u)
            for a, f in zip(self.AMPLITUDES, self.FREQUENCES_HZ, strict=True)
        )

    def ecart(self, t: float) -> float:
        """Écart pouce-doigts attendu (m)."""
        u = max(0.0, t - self.debut_s)
        return 0.07 + 0.05 * math.cos(2 * math.pi * u / 6.0)

    def echantillon(self, cote: str, perime_s: float) -> Echantillon | None:
        """Mesure synthétique ; None pendant la perte de la main gauche."""
        t = time.monotonic() - self.t0
        if cote == "left" and self.perte[0] <= t < self.perte[1]:
            return None
        r, p, y = self.angles(t)
        return Echantillon(self.r0 @ _rot(0, r) @ _rot(1, p) @ _rot(2, y), self.ecart(t), 0.0)

    def fermer(self) -> None:
        """Rien à fermer."""
