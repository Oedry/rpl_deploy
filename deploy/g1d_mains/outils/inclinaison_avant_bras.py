"""Inclinaison de l'axe de roulis du poignet (avant-bras) d'une posture, par la cinématique de l'URDF.

    cd deploy && python -m g1d_mains.outils.inclinaison_avant_bras

Lit les origines et axes des articulations dans le manifeste de la scène (extrait de l'URDF officiel),
enchaîne torse -> épaule -> coude, et donne l'angle de l'axe x du repère du coude (axe de roulis du
poignet) avec l'horizontale, dans le repère du torse. 0° = avant-bras horizontal. Sans MuJoCo.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from g1d_mains.config import charger, pose_posture
from g1d_mains.slots import AXES_BRAS, BRAS

MANIFESTE = Path(__file__).resolve().parents[2] / "deploy_mujoco/scene/g1d_dex1_1_manifest.json"


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axe_angle(axe: list[float], angle: float) -> np.ndarray:
    a = np.asarray(axe, dtype=float) / np.linalg.norm(axe)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def inclinaison_deg(cote: str, angles: dict[str, float], manifeste: Path = MANIFESTE) -> float:
    """Angle (°) de l'axe de roulis du poignet avec l'horizontale ; positif = vers le haut."""
    articulations = json.loads(manifeste.read_text(encoding="utf-8"))["joints"]
    r = np.eye(3)
    for axe in AXES_BRAS:
        j = articulations[f"{cote}_{axe}_joint"]
        r = r @ _rpy(*j["origin_rpy"]) @ _axe_angle(j["axis"], angles.get(axe, 0.0))
    return math.degrees(math.asin(float(r[2, 0])))


def main() -> None:
    """Affiche l'inclinaison pour la posture du YAML et quelques angles de coude."""
    pose = pose_posture(charger())
    for cote in ("left", "right"):
        angles = {axe: pose[i] for axe, i in zip(AXES_BRAS, BRAS[cote], strict=True)}
        print(f"{cote:5s} posture du YAML {angles} -> {inclinaison_deg(cote, angles):+.2f}°")
    for coude in (-0.2, 0.0, 0.2, 1.57):
        print(f"coude = {coude:+.2f} rad -> {inclinaison_deg('left', {'elbow': coude}):+.2f}°")


if __name__ == "__main__":
    main()
