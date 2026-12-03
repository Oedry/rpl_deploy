# PROVENANCE (mission M-PACK) : copié depuis rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4 — deploy/deploy_real/backend.py. inchangé (aucun import externe au package).
# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/backend.py).
# Interface backend-agnostique du runtime réel. AUCUN import mujoco ni unitree_sdk2 ici :
# tout backend (MuJoCo / mock / DDS) est injecté dans runtime.py via cette interface.
# Contrats :
#   read_state()  -> dict "lowstate-like" (voir LowStateLike ci-dessous) ou None si perdu
#   write_cmd()   <- dict "lowcmd-like" (29 moteurs, ordre mapping.md)
#   advance(dt)   -> fait avancer le temps/la physique de dt secondes (500 Hz writer)
#   close()
"""Interface backend pour le runtime réel (M1.7).

Un backend expose l'état du robot au format "lowstate-like" (dict) et applique les
commandes au format "lowcmd-like" (dict). Le runtime (runtime.py) ne connaît que ces
dicts : aucun import mujoco / unitree_sdk2 dans runtime.py ni teleop.py (règle absolue 2).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# Nombre de moteurs G1 29dof — source : unitree_sdk2_python example/g1/low_level/
# g1_low_level_example.py (G1_NUM_MOTOR = 29), cf. mapping.md.
G1_NUM_MOTOR = 29

# Champs du dict read_state() (lowstate-like, reflet de unitree_hg LowState_) :
#   "t"                : float, temps backend (s)
#   "base_pos"         : (3,)  position monde du bassin (m)
#   "base_quat"        : (4,)  quaternion w,x,y,z du bassin/IMU dans le monde
#   "base_lin_vel"     : (3,)  vitesse linéaire monde (m/s)
#   "base_ang_vel"     : (3,)  vitesse angulaire TRAME CORPS = gyroscope IMU (rad/s)
#   "imu_quaternion"   : (4,)  quaternion IMU (w,x,y,z)
#   "imu_gyroscope"    : (3,)  gyro IMU trame corps (rad/s)
#   "imu_accelerometer": (3,)  accéléromètre IMU (m/s^2)
#   "joint_q"          : (29,) positions moteurs, ordre mapping.md
#   "joint_dq"         : (29,) vitesses moteurs, ordre mapping.md
#   "mode_machine"     : int   recopié dans chaque lowcmd (source exemple SDK g1_low_level)
LOWSTATE_FIELDS = (
    "t", "base_pos", "base_quat", "base_lin_vel", "base_ang_vel",
    "imu_quaternion", "imu_gyroscope", "imu_accelerometer",
    "joint_q", "joint_dq", "mode_machine",
)

# Champs du dict write_cmd() (lowcmd-like, reflet de unitree_hg LowCmd_.motor_cmd[29]) :
#   "q"  : (29,) cible de position (rad)
#   "dq" : (29,) cible de vitesse (rad/s)
#   "tau": (29,) couple feedforward (N.m)
#   "kp" : (29,) gain proportionnel
#   "kd" : (29,) gain dérivé
#   "mode": (29,) mode moteur (1 = Enable, 0 = Disable — source exemple SDK g1_low_level)
#   "mode_pr": int (0 = Mode.PR, 1 = Mode.AB — source exemple SDK)
#   "mode_machine": int (recopié du lowstate — source exemple SDK)
LOWCMD_FIELDS = ("q", "dq", "tau", "kp", "kd", "mode", "mode_pr", "mode_machine")


def make_lowcmd() -> dict:
    """lowcmd-like vide, 29 moteurs, ordre mapping.md."""
    return {
        "q": np.zeros(G1_NUM_MOTOR, dtype=np.float32),
        "dq": np.zeros(G1_NUM_MOTOR, dtype=np.float32),
        "tau": np.zeros(G1_NUM_MOTOR, dtype=np.float32),
        "kp": np.zeros(G1_NUM_MOTOR, dtype=np.float32),
        "kd": np.zeros(G1_NUM_MOTOR, dtype=np.float32),
        "mode": np.ones(G1_NUM_MOTOR, dtype=np.int8),  # 1 = Enable (exemple SDK g1_low_level)
        "mode_pr": 0,      # Mode.PR = 0 (exemple SDK g1_low_level/g1_low_level_example.py)
        "mode_machine": 0,
    }


def make_damping_cmd(kd: float = 3.0) -> dict:
    """Commande d'amorti (§2) : q=dq=tau=kp=0, kd>0 -> le robot s'affaisse doucement."""
    cmd = make_lowcmd()
    cmd["kd"] = np.full(G1_NUM_MOTOR, kd, dtype=np.float32)
    return cmd


class Backend:
    """Interface que tout backend doit implémenter (injectée dans runtime.Runtime)."""

    name = "abstract"

    def read_state(self) -> Optional[dict]:
        """État courant lowstate-like, ou None si le lowstate est perdu (watchdog runtime)."""
        raise NotImplementedError

    def write_cmd(self, cmd: dict) -> None:
        """Applique une commande lowcmd-like (appelée à 500 Hz par le writer du runtime)."""
        raise NotImplementedError

    def advance(self, dt: float) -> None:
        """Avance le temps/la physique de dt secondes (mj_step en sim, sleep sur le robot)."""
        raise NotImplementedError

    def is_active(self) -> bool:
        """§14 : le backend reste actif (sim : toujours True ; DDS : tant que le garde est actif)."""
        return True

    def close(self) -> None:
        pass
