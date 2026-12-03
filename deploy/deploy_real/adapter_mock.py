# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/adapter_mock.py).
# Adapter mock statique (CI rapide, aucun mujoco ni SDK) : robot DEBOUT, fréquence
# configurable. read_state() retourne un lowstate-like figé (z = 0.74, pose STAND),
# write_cmd() mémorise la dernière commande, advance() fait avancer l'horloge virtuelle.
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEPLOY_MUJOCO = os.path.abspath(os.path.join(_HERE, "..", "deploy_mujoco"))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_DEPLOY_MUJOCO, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend import Backend, G1_NUM_MOTOR  # noqa: E402
from rpl_lane import STAND  # noqa: E402  (pose par défaut 29 DDL, contrat repo)


class MockBackend(Backend):
    """Robot statique debout. `freq` = fréquence de l'horloge virtuelle (Hz, défaut 500)."""

    name = "mock"

    def __init__(self, freq: float = 500.0, drop_lowstate_after: float = -1.0):
        self.dt = 1.0 / float(freq)
        self.t = 0.0
        self.drop_lowstate_after = float(drop_lowstate_after)  # <0 = jamais
        self.last_cmd = None
        self.n_cmd = 0
        self._stand_q = np.asarray(STAND, dtype=np.float64).copy()

    def read_state(self) -> dict | None:
        if self.drop_lowstate_after >= 0 and self.t >= self.drop_lowstate_after:
            return None  # simule la perte de lowstate (test watchdog)
        return {
            "t": self.t,
            "base_pos": np.array([0.0, 0.0, 0.74]),
            "base_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "base_lin_vel": np.zeros(3),
            "base_ang_vel": np.zeros(3),
            "imu_quaternion": np.array([1.0, 0.0, 0.0, 0.0]),
            "imu_gyroscope": np.zeros(3),
            "imu_accelerometer": np.array([0.0, 0.0, -9.81]),
            "joint_q": self._stand_q.copy(),
            "joint_dq": np.zeros(G1_NUM_MOTOR),
            "mode_machine": 0,
        }

    def write_cmd(self, cmd: dict) -> None:
        self.last_cmd = {k: (np.asarray(v).copy() if hasattr(v, "__len__") else v)
                         for k, v in cmd.items()}
        self.n_cmd += 1

    def advance(self, dt: float) -> None:
        self.t += float(dt)

    def close(self) -> None:
        pass
