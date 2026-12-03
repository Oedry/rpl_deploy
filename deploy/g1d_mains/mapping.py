"""Fonctions pures : main Leap -> consignes de poignet et de pince. Aucune dépendance à ROS, DDS ou MuJoCo."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from g1d_mains.slots import COURSE_MACHOIRE_M, Q_PINCE_COURSE_UNITREE, Q_PINCE_OUVERTE_MAX

# --------------------------------------------------------------------------------------------------
# Pince
# --------------------------------------------------------------------------------------------------


def ecart_pouce_doigts(bouts: Sequence[Sequence[float]]) -> float | None:
    """Écartement (m) entre le bout du pouce (indice 0) et les quatre autres doigts (indices 1 à 4).

    Mélange 75 % du plus proche et 25 % de la moyenne : un seul doigt qui pince suffit à fermer.
    Rend None si moins de deux doigts sont fournis.
    """
    if len(bouts) < 2:
        return None
    pouce = np.asarray(bouts[0][:3], dtype=float)
    distances = [float(np.linalg.norm(np.asarray(b[:3], dtype=float) - pouce)) for b in bouts[1:5]]
    return 0.75 * min(distances) + 0.25 * sum(distances) / len(distances)


def fermeture_depuis_ecart(
    ecart_m: float, ouvert_m: float, ferme_m: float, gamma: float, gain: float
) -> float:
    """Fermeture de la pince dans [0, 1] : 0 = main ouverte, 1 = pouce contre les doigts."""
    plage = ouvert_m - ferme_m
    if plage <= 1e-4:
        raise ValueError(f"calibration de pince incohérente : ouvert={ouvert_m} m, fermé={ferme_m} m")
    lineaire = min(max((ouvert_m - ecart_m) / plage, 0.0), 1.0)
    return min(max((lineaire**gamma) * gain, 0.0), 1.0)


def q_pince_depuis_fermeture(fermeture: float, q_ouverte: float = Q_PINCE_OUVERTE_MAX) -> float:
    """Angle moteur de la pince Dex1 : 0 rad = fermée, `q_ouverte` = ouverte. Convention du vrai moteur."""
    if not 0.0 < q_ouverte <= Q_PINCE_OUVERTE_MAX:
        raise ValueError(f"q_ouverte doit être dans ]0, {Q_PINCE_OUVERTE_MAX}] rad, reçu {q_ouverte}")
    return q_ouverte * (1.0 - min(max(fermeture, 0.0), 1.0))


def machoire_depuis_q_pince(q_moteur: float) -> float:
    """Course d'une mâchoire (m, 0 = fermée) pour un angle moteur. Conversion de simulation d'Unitree."""
    q = min(max(q_moteur, 0.0), Q_PINCE_COURSE_UNITREE)
    return q * COURSE_MACHOIRE_M / Q_PINCE_COURSE_UNITREE


def q_pince_depuis_machoire(course_m: float) -> float:
    """Inverse de `machoire_depuis_q_pince`."""
    return course_m * Q_PINCE_COURSE_UNITREE / COURSE_MACHOIRE_M


class LisseurPince:
    """Lissage exponentiel avec zone morte ; les extrêmes 0 et 1 passent toujours."""

    def __init__(self, alpha: float, zone_morte: float) -> None:
        """`alpha` dans ]0, 1] : part de l'écart corrigée à chaque mesure."""
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha doit être dans ]0, 1], reçu {alpha}")
        self.alpha = alpha
        self.zone_morte = zone_morte
        self.valeur: float | None = None

    def maj(self, cible: float) -> float:
        """Intègre une nouvelle fermeture cible et rend la fermeture lissée."""
        if self.valeur is None:
            self.valeur = cible
        elif abs(cible - self.valeur) >= self.zone_morte or cible in (0.0, 1.0):
            self.valeur += self.alpha * (cible - self.valeur)
        return self.valeur


# --------------------------------------------------------------------------------------------------
# Orientation de la main
# --------------------------------------------------------------------------------------------------


def _matrice_quaternion(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(n) or n < 1e-6:
        raise ValueError("quaternion nul ou non fini")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrice_main_robot(quat_xyzw: Sequence[float], cote: str) -> np.ndarray:
    """Repère de la main dans le repère robot (x = doigts, y = paume, z = x ^ y), depuis le quaternion Leap.

    Leap « desktop » : x à droite, y en haut, z vers l'opérateur.
    Repère robot : x devant, y à gauche, z en haut.
    Reprend `quat_to_robot_hand_matrix` du dépôt, avec une erreur explicite si le quaternion est dégénéré.
    """
    r = _matrice_quaternion(*quat_xyzw)
    paume_leap = -r[:, 1]
    doigts_leap = -r[:, 2]
    x_rob = np.array([-doigts_leap[2], -doigts_leap[0], doigts_leap[1]])
    paume_rob = np.array([-paume_leap[2], -paume_leap[0], paume_leap[1]])
    y_brut = -paume_rob if cote == "left" else paume_rob
    x_rob /= np.linalg.norm(x_rob)
    y_rob = y_brut - float(np.dot(y_brut, x_rob)) * x_rob
    ny = np.linalg.norm(y_rob)
    if ny < 1e-6:
        raise ValueError("orientation de main dégénérée")
    y_rob /= ny
    return np.column_stack((x_rob, y_rob, np.cross(x_rob, y_rob)))


def angles_xyz(r: np.ndarray) -> tuple[float, float, float]:
    """Décompose R = Rx(roll) . Ry(pitch) . Rz(yaw) : l'ordre de la chaîne du poignet."""
    pitch = math.asin(min(max(float(r[0, 2]), -1.0), 1.0))
    roll = math.atan2(-float(r[1, 2]), float(r[2, 2]))
    yaw = math.atan2(-float(r[0, 1]), float(r[0, 0]))
    return roll, pitch, yaw


def rotation_relative_poignet(
    r_neutre: np.ndarray,
    r_main: np.ndarray,
    gain: Sequence[float],
    signe: Sequence[float],
    amplitude: Sequence[float],
) -> np.ndarray:
    """Rotation de la main depuis sa pose neutre, en angles (roll, pitch, yaw) du poignet, bornée par axe."""
    rel = angles_xyz(r_neutre.T @ r_main)
    sortie = np.array([signe[k] * gain[k] * rel[k] for k in range(3)], dtype=float)
    lim = np.asarray(amplitude, dtype=float)
    return np.clip(sortie, -lim, lim)


class FiltreSecondOrdre:
    """Filtre critique-amorti sur trois axes : consigne lissée et continue en vitesse."""

    def __init__(self, omega: float, zeta: float) -> None:
        """`omega` en rad/s, `zeta` sans unité (> 1 : sur-amorti)."""
        self.omega = omega
        self.zeta = zeta
        self.q = np.zeros(3)
        self.qd = np.zeros(3)

    def remettre(self, q: Sequence[float] | None = None) -> None:
        """Repart d'une valeur (zéro par défaut) à vitesse nulle."""
        self.q = np.zeros(3) if q is None else np.asarray(q, dtype=float).copy()
        self.qd = np.zeros(3)

    def pas(self, cible: Sequence[float], dt: float) -> np.ndarray:
        """Avance d'un pas `dt` (borné à [1 ms, 50 ms]) vers `cible`."""
        dt = min(max(dt, 0.001), 0.05)
        qdd = (
            self.omega**2 * (np.asarray(cible, dtype=float) - self.q) - 2.0 * self.zeta * self.omega * self.qd
        )
        self.qd = self.qd + qdd * dt
        self.q = self.q + self.qd * dt
        return self.q.copy()


def appliquer_zone_morte(precedent: np.ndarray, nouveau: np.ndarray, zone: float) -> np.ndarray:
    """Garde l'ancienne valeur d'un axe tant que la nouvelle s'en écarte de moins de `zone`."""
    sortie = precedent.copy()
    bouge = np.abs(nouveau - precedent) >= zone
    sortie[bouge] = nouveau[bouge]
    return sortie


# --------------------------------------------------------------------------------------------------
# Consigne publiée
# --------------------------------------------------------------------------------------------------


def pas_limite(courant: float, cible: float, vitesse_max: float, dt: float) -> float:
    """Avance de `courant` vers `cible` d'au plus `vitesse_max * dt`."""
    pas = vitesse_max * dt
    return courant + min(max(cible - courant, -pas), pas)


class AntiSerrage:
    """Évite de laisser une pince serrée en force : au-delà d'une durée, l'effort de serrage est réduit.

    Serrer, c'est viser plus fermé que la position mesurée (q_cible < q_mesure - seuil). Après `duree_max_s`
    de serrage continu, la consigne est remontée à q_mesure - relache : l'effort tombe à kp x relache.
    Au-dessus de `temperature_coupure_c`, la consigne est la position mesurée : effort nul.
    """

    def __init__(
        self, seuil: float, duree_max_s: float, relache: float, temperature_coupure_c: float
    ) -> None:
        """Seuil et relâche en rad moteur."""
        self.seuil = seuil
        self.duree_max_s = duree_max_s
        self.relache = relache
        self.temperature_coupure_c = temperature_coupure_c
        self.duree_serrage = 0.0
        self.etat = "libre"  # libre | serre | relache | chaud

    def corriger(self, q_cible: float, q_mesure: float, temperature_c: float, dt: float) -> float:
        """Rend la consigne corrigée et met à jour `etat`."""
        if temperature_c >= self.temperature_coupure_c:
            self.etat = "chaud"
            return max(q_cible, q_mesure)
        if q_cible < q_mesure - self.seuil:
            self.duree_serrage += dt
        else:
            self.duree_serrage = 0.0
        if self.duree_serrage > self.duree_max_s:
            self.etat = "relache"
            return max(q_cible, q_mesure - self.relache)
        self.etat = "serre" if self.duree_serrage > 0.0 else "libre"
        return q_cible
