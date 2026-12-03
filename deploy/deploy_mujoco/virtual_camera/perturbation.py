"""Erreur d'arrivée de la pose (contrainte e).

La pose DEMANDÉE au planificateur n'est jamais la pose réelle : on perturbe
(x, y, yaw, z, roll, pitch) avec des tolérances par défaut INITIALES, graine
fixée, puis la pose perturbée est celle qui est placée/publiée. Les tolérances
doivent être remplacées par les valeurs MESURÉES en tâche C (dispersion
d'arrêt) : elles vivent dans virtual_camera/perturbation_tolerances.yaml.

Tolérances initiales (à remplacer par les mesures C.2) :
  x, y : ±0.10 m ; yaw : ±10 deg (0.175 rad) ; roll, pitch : ±0.05 rad ; z : ±0.03 m.
"""

import os

import numpy as np
import yaml

TOLERANCES_YAML = os.path.join(os.path.dirname(__file__), "perturbation_tolerances.yaml")

DEFAULT_TOLERANCES = {
    "x_m": 0.10,
    "y_m": 0.10,
    "yaw_rad": 0.1745,      # 10 deg
    "roll_rad": 0.05,
    "pitch_rad": 0.05,
    "z_m": 0.03,
}


def load_tolerances() -> dict:
    """Tolérances engagées (yaml) sinon défauts initiaux. Mesures C -> yaml."""
    if os.path.exists(TOLERANCES_YAML):
        with open(TOLERANCES_YAML) as f:
            data = yaml.safe_load(f)
        tol = dict(DEFAULT_TOLERANCES)
        tol.update({k: float(v) for k, v in data.items()})
        return tol
    return dict(DEFAULT_TOLERANCES)


class PosePerturber:
    """Perturbation gaussienne bornée (clip à la tolérance), graine fixée."""

    def __init__(self, seed: int = 0, tolerances: dict | None = None):
        self.rng = np.random.default_rng(int(seed))
        self.tol = tolerances or load_tolerances()

    def perturb(self, x: float, y: float, yaw: float,
                z: float | None = None) -> dict:
        tol = self.tol

        def sample(key: str) -> float:
            return float(np.clip(self.rng.normal(0.0, tol[key] / 2.0), -tol[key], tol[key]))

        out = {
            "x": x + sample("x_m"),
            "y": y + sample("y_m"),
            "yaw": yaw + sample("yaw_rad"),
            "roll": sample("roll_rad"),
            "pitch": sample("pitch_rad"),
        }
        if z is not None:
            out["z"] = z + sample("z_m")
        return out

    def perturbation_summary(self, planned: dict, actual: dict) -> dict:
        return {
            key: float(actual.get(key, planned.get(key, 0.0)) - planned.get(key, 0.0))
            for key in ("x", "y", "yaw", "roll", "pitch", "z")
            if key in actual or key in planned
        }
