"""Robot virtuel : placement PAR NOM des joints + cinématique (contrainte a).

La pose caméra n'est JAMAIS imposée : elle découle de mj_forward après
placement de la base libre (x, y, yaw[, z]) et des 29 joints du contrat
(pose par défaut du contrôleur, fastsac DEFAULT29 en phase 1). Une pose
caméra directe est impossible par construction : aucune API n'expose d'écriture
de cam_xpos.

RPL (phase 2) : les commandes de hauteur/taille RPL exigent une cinématique
inverse (accroupissement = changer default_angles ou re-piloter les jambes) —
non faisable proprement sans IK ; voir rapport (ce qui est faisable : la pose
caméra RPL en stance, hauteur 0.75 fixe, en utilisant STAND de rpl_lane).
"""

import math

import mujoco
import numpy as np

from rpl_lane import BODY_JOINT_NAMES
from rpl_actuators import build_rpl_actuator_mapping
from policy_fastsac import DEFAULT29


def yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def quat_to_yaw_wxyz(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class VirtualRobot:
    """Instance MuJoCo privée du robot dans une scène ; placement par noms."""

    def __init__(self, scene_xml: str, controller: str = "fastsac"):
        import os

        if controller != "fastsac":
            raise NotImplementedError(
                "Seul fastsac est supporté en phase 1 (RPL phase 2 : exige une "
                "cinématique inverse pour la hauteur, voir en-tête de module)."
            )
        self.m = mujoco.MjModel.from_xml_path(scene_xml)
        self.d = mujoco.MjData(self.m)
        self.mapping = build_rpl_actuator_mapping(self.m, BODY_JOINT_NAMES)
        self.qposadr = self.mapping.qpos_adr
        self.dofadr = self.mapping.dof_adr
        self.default_angles = np.asarray(DEFAULT29, dtype=np.float64)
        cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
        if cam_id < 0:
            raise RuntimeError("head_camera absente de la scène")
        self.cam_id = cam_id
        self.torso_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.pelvis_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.mid360_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "mid360_link")
        if min(self.cam_id, self.torso_id, self.pelvis_id, self.mid360_id) < 0:
            raise RuntimeError("bodies/caméra du contrat introuvables dans la scène")

    # ------------------------------------------------------------- placement
    def place(self, x: float, y: float, yaw: float, z: float | None = None,
              joint_angles: np.ndarray | None = None) -> None:
        """
        Place le robot (base libre + 29 joints par NOM) et met à jour la
        cinématique. z=None : conserve le z courant (utile pour le yaw pur) ;
        sinon z explicite (spawn : laisser la descente au sol à l'appelant).
        """
        d, m = self.d, self.m
        if z is not None:
            d.qpos[2] = float(z)
        d.qpos[0] = float(x)
        d.qpos[1] = float(y)
        d.qpos[3:7] = yaw_to_quat_wxyz(float(yaw))
        angles = self.default_angles if joint_angles is None else np.asarray(joint_angles, dtype=np.float64)
        if angles.shape != (29,):
            raise ValueError(f"joint_angles doit avoir 29 valeurs ({angles.shape})")
        d.qpos[7:] = 0.0          # joints hors contrat (mains 43 dof)
        d.qpos[self.qposadr] = angles
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(m, d)

    def settle_to_ground(self, spawn_z: float = 0.82) -> float:
        """Descente jusqu'au contact (même procédure que FastsacLane.spawn)."""
        d = self.d
        z0 = float(d.qpos[2])
        for dz in np.arange(0.0, -0.30, -0.0005):
            d.qpos[2] = z0 + dz
            mujoco.mj_forward(self.m, d)
            if d.ncon > 0:
                d.qpos[2] = z0 + dz + 0.001
                break
        mujoco.mj_forward(self.m, d)
        return float(d.qpos[2])

    # ------------------------------------------------------------ capteurs
    def camera_pose_world(self) -> tuple[np.ndarray, np.ndarray]:
        """(position, rotation) monde de head_camera, après mj_forward."""
        return (
            self.d.cam_xpos[self.cam_id].copy(),
            self.d.cam_xmat[self.cam_id].reshape(3, 3).copy(),
        )

    def camera_pose_odom(self) -> dict:
        """Pose caméra en repère monde (= odom, vérité terrain sim)."""
        pos, R = self.camera_pose_world()
        yaw = math.atan2(R[1, 0], R[0, 0])
        pitch = -math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
        roll = math.atan2(R[2, 1], R[2, 2])
        return {
            "frame_id": "odom",
            "position_m": [float(v) for v in pos],
            "yaw_rad": yaw,
            "pitch_rad": pitch,
            "roll_rad": roll,
        }

    def robot_pose(self) -> tuple[float, float, float]:
        return (
            float(self.d.qpos[0]),
            float(self.d.qpos[1]),
            quat_to_yaw_wxyz(self.d.qpos[3:7]),
        )

    def mid360_pose_world(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.d.xpos[self.mid360_id].copy(),
            self.d.xmat[self.mid360_id].reshape(3, 3).copy(),
        )
