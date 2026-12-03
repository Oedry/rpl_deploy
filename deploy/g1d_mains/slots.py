"""Table des 35 emplacements de `rt/lowcmd` / `rt/lowstate` (unitree_hg) pour le G1-D Dex1-1.

Chaque emplacement a exactement un propriétaire. Sources :
- xr_teleoperate (Unitree), `G1_29_Arm_Internal_Dex1_Controller` : pinces aux emplacements 31 (gauche) et
  33 (droite), gains pince 5 / 0,05, poignets 40 / 1,5, bras 80 / 3, emplacements >= 29 non utilisés : mode 0.
- unitree_sim_isaaclab (Unitree), `tasks/common_observations/g1d_state.py` : sur le G1-D, 12 = lacet de taille
  (`torso_Joint`), 13/14 = tangage de taille (piloté par le robot via `rt/waistpitchcmd`), 15..28 = bras,
  0..11 absents (pas de jambes).
- URDF officiel `g1_d_with_dex1_1.urdf` : butées articulaires.
- Relecture du 03/12 : pince 0 rad = fermée, 5,2 rad = ouverte (butée mesurée vers 5,35), taille 180 / 2,6.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

N_EMPLACEMENTS = 35
COTES = ("left", "right")

POIGNETS: dict[str, tuple[int, int, int]] = {"left": (19, 20, 21), "right": (26, 27, 28)}  # roll, pitch, yaw
PINCES: dict[str, int] = {"left": 31, "right": 33}
BRAS: dict[str, tuple[int, int, int, int]] = {"left": (15, 16, 17, 18), "right": (22, 23, 24, 25)}
LACET_TAILLE = 12
AXES_BRAS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
AXES_POIGNET = ("wrist_roll", "wrist_pitch", "wrist_yaw")

Q_PINCE_OUVERTE_MAX = 5.2  # rad moteur ; ne jamais viser au-delà (butée vers 5,35)
Q_PINCE_COURSE_UNITREE = (
    5.4  # rad moteur pour la course complète des mâchoires (Unitree, conversions de simulation)
)
COURSE_MACHOIRE_M = 0.041  # course d'une mâchoire dans l'URDF officiel


class Role(Enum):
    """Qui décide de la consigne d'un emplacement."""

    TELEOP = "teleop"  # poignets et pinces : seule la téléop les vise
    POSTURE = "posture"  # épaules et coudes : posture fixe tenue par le pont
    TENU = "tenu"  # lacet de taille : tenu sur sa position mesurée
    LIBRE = "libre"  # absent sur le G1-D ou piloté ailleurs : mode 0, kp = kd = 0


@dataclass(frozen=True)
class Emplacement:
    """Description d'un emplacement moteur piloté par le pont."""

    indice: int
    articulation: str  # nom de l'articulation dans l'URDF / le MJCF
    role: Role
    kp: float
    kd: float
    borne_basse: float
    borne_haute: float
    vitesse_max: float  # rad/s, appliquée par le pont à la consigne publiée
    ecart_mesure_max: (
        float | None
    )  # rad : la consigne reste à cette distance de la mesure (None : pas de contrainte)


def _table() -> dict[int, Emplacement]:
    table: dict[int, Emplacement] = {}
    # Lacet de taille : tenu sur la mesure (gains de la relecture).
    table[LACET_TAILLE] = Emplacement(
        LACET_TAILLE, "torso_Joint", Role.TENU, 180.0, 2.6, -2.6, 2.6, 0.2, None
    )
    # Bras (URDF, marge 0,1 rad) : posture, vitesse lente.
    bornes_bras = {
        "shoulder_pitch": (-2.98, 2.57),
        "shoulder_roll": {"left": (-1.48, 2.15), "right": (-2.15, 1.48)},
        "shoulder_yaw": (-2.51, 2.51),
        "elbow": (-0.94, 1.99),
    }
    for cote in COTES:
        for axe, i in zip(AXES_BRAS, BRAS[cote], strict=True):
            b = bornes_bras[axe]
            bas, haut = b[cote] if isinstance(b, dict) else b
            table[i] = Emplacement(i, f"{cote}_{axe}_joint", Role.POSTURE, 80.0, 3.0, bas, haut, 0.3, None)
        # Poignets : bornes de la relecture (URDF : roll ±1,97, pitch/yaw ±1,61), 1 rad/s.
        for axe, i, borne in zip(AXES_POIGNET, POIGNETS[cote], (1.9, 1.5, 1.5), strict=True):
            table[i] = Emplacement(i, f"{cote}_{axe}_joint", Role.TELEOP, 40.0, 1.5, -borne, borne, 1.0, 0.5)
        # Pince : 0 fermée, 5,2 ouverte. Écart à la mesure 0,18 rad comme xr_teleoperate (DELTA_GRIPPER_CMD) :
        # l'effort de serrage reste sous kp x 0,18 = 0,9 N·m.
        i = PINCES[cote]
        table[i] = Emplacement(i, f"{cote}_dex1", Role.TELEOP, 5.0, 0.05, 0.0, Q_PINCE_OUVERTE_MAX, 2.0, 0.18)
    return table


TABLE: dict[int, Emplacement] = _table()
PILOTES: tuple[int, ...] = tuple(sorted(TABLE))  # emplacements en mode 1
TELEOP: tuple[int, ...] = tuple(i for i in PILOTES if TABLE[i].role is Role.TELEOP)
POSTURE: tuple[int, ...] = tuple(i for i in PILOTES if TABLE[i].role is Role.POSTURE)
LIBRES: tuple[int, ...] = tuple(i for i in range(N_EMPLACEMENTS) if i not in TABLE)


def borner(i: int, q: float) -> float:
    """Ramène `q` dans les bornes de l'emplacement `i`."""
    e = TABLE[i]
    return min(max(q, e.borne_basse), e.borne_haute)
