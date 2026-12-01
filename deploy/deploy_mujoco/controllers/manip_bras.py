import math
import os
import sys
import time

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/site-packages",
):
    if os.path.isdir(_ros_path) and _ros_path not in sys.path:
        sys.path.append(_ros_path)

import mujoco
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
]
RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

# Posture de repos naturelle (bras légèrement fléchis devant le torse)
NEUTRAL_ARM_Q = {
    "left":  np.array([-0.25,  0.18, 0.0, 0.45], dtype=np.float64),
    "right": np.array([-0.25, -0.18, 0.0, 0.45], dtype=np.float64),
}

# Posture préférentielle dans l'espace nul de l'IK (garde naturellement les coudes vers le bas/extérieur)
POSTURE_PREF_Q = {
    "left":  np.array([-0.35,  0.22, 0.0, 0.55], dtype=np.float64),
    "right": np.array([-0.35, -0.22, 0.0, 0.55], dtype=np.float64),
}

MAX_ARM_RATE = 8.0          # rad/s
SIGNAL_WARN_SEC = 0.40
IK_ITERATIONS = 12
IK_DAMPING = 0.03
IK_NULLSPACE_WEIGHT = 0.05


class ArmPoseSubscriber(Node):
    """Nœud ROS 2 écoutant les positions cibles 3D normalisées des poignets /arm_pose/{left,right}/target_xyz."""

    def __init__(self, initial_norm_targets: dict[str, np.ndarray]):
        super().__init__("mujoco_manip_bras_controller")

        self.targets_norm = {
            "left": initial_norm_targets["left"].copy(),
            "right": initial_norm_targets["right"].copy(),
        }
        self.last_seen = {"left": 0.0, "right": 0.0}

        self.create_subscription(
            Float64MultiArray, "/arm_pose/left/target_xyz", lambda msg: self._on_target("left", msg), 10
        )
        self.create_subscription(
            Float64MultiArray, "/arm_pose/right/target_xyz", lambda msg: self._on_target("right", msg), 10
        )

    def _on_target(self, side: str, msg: Float64MultiArray) -> None:
        if len(msg.data) < 3:
            return
        vec = np.array([float(msg.data[0]), float(msg.data[1]), float(msg.data[2])], dtype=np.float64)
        if not np.all(np.isfinite(vec)):
            return
        norm_r = float(np.linalg.norm(vec))
        if norm_r > 0.97:
            vec *= 0.97 / norm_r
        self.targets_norm[side] = vec
        self.last_seen[side] = time.monotonic()

    def get_state(self) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
        now = time.monotonic()
        targets_copy = {
            "left": self.targets_norm["left"].copy(),
            "right": self.targets_norm["right"].copy(),
        }
        active = {
            side: (self.last_seen[side] > 0.0 and (now - self.last_seen[side]) <= SIGNAL_WARN_SEC)
            for side in ("left", "right")
        }
        return targets_copy, active


def _clamp_arm_q(model: mujoco.MjModel, jnt_ids: list[int], q: np.ndarray, side: str) -> np.ndarray:
    out = q.copy()
    for i, jnt_id in enumerate(jnt_ids):
        low, high = model.jnt_range[jnt_id]
        # Évite que l'épaule ne rentre vers l'intérieur dans la cage thoracique
        if i == 1:  # shoulder_roll
            if side == "left":
                low = max(float(low), -0.05)
            else:
                high = min(float(high), 0.05)
        if low < high:
            out[i] = float(np.clip(out[i], low, high))
    return out


class ManipBrasController:
    """Contrôleur IK cartésien 3D des bras (4 DDL/bras) dans le repère du torse."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.ik_data = mujoco.MjData(model)
        self._last_wall = time.monotonic()

        self.joint_name_to_id: dict[str, int] = {}
        for j in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jname:
                self.joint_name_to_id[jname] = j

        self.arm_jnt_ids = {
            "left": [self.joint_name_to_id[n] for n in LEFT_ARM_JOINTS],
            "right": [self.joint_name_to_id[n] for n in RIGHT_ARM_JOINTS],
        }
        self.arm_qpos_adrs = {
            side: [int(model.jnt_qposadr[jid]) for jid in jids]
            for side, jids in self.arm_jnt_ids.items()
        }
        self.arm_dof_adrs = {
            side: [int(model.jnt_dofadr[jid]) for jid in jids]
            for side, jids in self.arm_jnt_ids.items()
        }

        # Résolution automatique des corps du torse, des épaules et des poignets
        sh_left_id = int(model.jnt_bodyid[self.arm_jnt_ids["left"][0]])
        self.torso_body_id = int(model.body_parentid[sh_left_id])

        self.shoulder_body_ids = {
            "left": int(model.jnt_bodyid[self.arm_jnt_ids["left"][0]]),
            "right": int(model.jnt_bodyid[self.arm_jnt_ids["right"][0]]),
        }
        self.wrist_body_ids = {}
        for side in ("left", "right"):
            wrist_jnt = self.joint_name_to_id.get(f"{side}_wrist_roll_joint", -1)
            if wrist_jnt >= 0:
                self.wrist_body_ids[side] = int(model.jnt_bodyid[wrist_jnt])
            else:
                self.wrist_body_ids[side] = int(model.jnt_bodyid[self.arm_jnt_ids[side][3]])

        # Calibration cinématique exacte depuis le modèle MuJoCo
        self.shoulder_origin_torso: dict[str, np.ndarray] = {}
        self.arm_reach_m: dict[str, float] = {}
        self._calibrate_kinematics()

        self.q_arm = {
            "left": NEUTRAL_ARM_Q["left"].copy(),
            "right": NEUTRAL_ARM_Q["right"].copy(),
        }
        self.smoothed_arms = {
            "left": NEUTRAL_ARM_Q["left"].copy(),
            "right": NEUTRAL_ARM_Q["right"].copy(),
        }

        initial_norm = {
            side: self._fk_normalized(side, self.q_arm[side])
            for side in ("left", "right")
        }

        if not rclpy.ok():
            rclpy.init()
        self.ros_node = ArmPoseSubscriber(initial_norm)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.ros_node)

        print(
            f"[BRAS] Contrôleur IK 3D actif (portée G={self.arm_reach_m['left']*100:.1f}cm, "
            f"D={self.arm_reach_m['right']*100:.1f}cm).",
            flush=True,
        )

    def _reset_ik_data_neutral(self) -> None:
        self.ik_data.qpos[:] = self.model.qpos0[:]
        self.ik_data.qpos[0:7] = (0.0, 0.0, 0.80, 1.0, 0.0, 0.0, 0.0)
        for side in ("left", "right"):
            for adr, val in zip(self.arm_qpos_adrs[side], NEUTRAL_ARM_Q[side]):
                self.ik_data.qpos[adr] = val

    def _calibrate_kinematics(self) -> None:
        self._reset_ik_data_neutral()
        # Bras tendus le long du corps pour mesurer la longueur exacte épaule -> poignet
        for side in ("left", "right"):
            straight_q = [0.0, 0.0, 0.0, 0.5 * math.pi]
            for adr, val in zip(self.arm_qpos_adrs[side], straight_q):
                self.ik_data.qpos[adr] = val
        mujoco.mj_kinematics(self.model, self.ik_data)
        mujoco.mj_comPos(self.model, self.ik_data)

        p_torso = self.ik_data.xpos[self.torso_body_id].copy()
        r_torso = self.ik_data.xmat[self.torso_body_id].reshape(3, 3).copy()

        for side in ("left", "right"):
            p_sh_w = self.ik_data.xpos[self.shoulder_body_ids[side]]
            p_wr_w = self.ik_data.xpos[self.wrist_body_ids[side]]
            p_sh_t = r_torso.T @ (p_sh_w - p_torso)
            p_wr_t = r_torso.T @ (p_wr_w - p_torso)
            self.shoulder_origin_torso[side] = p_sh_t
            self.arm_reach_m[side] = max(float(np.linalg.norm(p_wr_t - p_sh_t)), 0.30)

    def _fk_normalized(self, side: str, q_side: np.ndarray) -> np.ndarray:
        self._reset_ik_data_neutral()
        for adr, val in zip(self.arm_qpos_adrs[side], q_side):
            self.ik_data.qpos[adr] = float(val)
        mujoco.mj_kinematics(self.model, self.ik_data)
        mujoco.mj_comPos(self.model, self.ik_data)

        p_torso = self.ik_data.xpos[self.torso_body_id]
        r_torso = self.ik_data.xmat[self.torso_body_id].reshape(3, 3)
        p_wr_t = r_torso.T @ (self.ik_data.xpos[self.wrist_body_ids[side]] - p_torso)
        return (p_wr_t - self.shoulder_origin_torso[side]) / self.arm_reach_m[side]

    def sync_from_qpos(self, d: mujoco.MjData, qpos_adr: np.ndarray, body_joint_names: list[str]) -> None:
        """Synchronise l'état interne IK et la cible ROS sur la posture réelle actuelle du robot (bascule B)."""
        name_to_idx = {n: i for i, n in enumerate(body_joint_names)}
        for side, jnames in (("left", LEFT_ARM_JOINTS), ("right", RIGHT_ARM_JOINTS)):
            q_curr = np.array(
                [float(d.qpos[qpos_adr[name_to_idx[jn]]]) for jn in jnames],
                dtype=np.float64,
            )
            self.q_arm[side] = q_curr.copy()
            self.smoothed_arms[side] = q_curr.copy()
            self.ros_node.targets_norm[side] = self._fk_normalized(side, q_curr)

    def _sanitize_target_torso(self, side: str, norm_vec: np.ndarray) -> np.ndarray:
        p_t = self.shoulder_origin_torso[side] + self.arm_reach_m[side] * norm_vec

        # Évite que le poignet ne traverse le buste
        if p_t[0] < 0.14 and abs(p_t[1]) < 0.16 and -0.35 < p_t[2] < 0.25:
            p_t[0] = 0.15

        # Empêche le croisement excessif des deux bras au centre
        if side == "left":
            p_t[1] = max(float(p_t[1]), -0.04)
        else:
            p_t[1] = min(float(p_t[1]), 0.04)

        return p_t

    def _solve_arm_ik(self, side: str, target_pos_torso: np.ndarray) -> np.ndarray:
        self._reset_ik_data_neutral()
        q = self.q_arm[side].copy()
        jnt_ids = self.arm_jnt_ids[side]
        qpos_adrs = self.arm_qpos_adrs[side]
        dof_adrs = self.arm_dof_adrs[side]
        wrist_bid = self.wrist_body_ids[side]
        q_pref = POSTURE_PREF_Q[side]

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        eye4 = np.eye(4, dtype=np.float64)

        for _ in range(IK_ITERATIONS):
            for adr, val in zip(qpos_adrs, q):
                self.ik_data.qpos[adr] = float(val)

            # mj_comPos est indispensable après mj_kinematics pour remplir ik_data.cdof (utilisé par mj_jacBody)
            mujoco.mj_kinematics(self.model, self.ik_data)
            mujoco.mj_comPos(self.model, self.ik_data)

            p_torso = self.ik_data.xpos[self.torso_body_id]
            r_torso = self.ik_data.xmat[self.torso_body_id].reshape(3, 3)

            target_world = p_torso + r_torso @ target_pos_torso
            curr_world = self.ik_data.xpos[wrist_bid]
            err_world = target_world - curr_world

            if float(np.linalg.norm(err_world)) < 1e-4:
                break

            jacp.fill(0.0)
            mujoco.mj_jacBody(self.model, self.ik_data, jacp, None, wrist_bid)
            j_arm = jacp[:, dof_adrs]

            # Jacobienne amortie (Levenberg-Marquardt) + régularisation posture naturelle dans l'espace nul
            jjt = j_arm @ j_arm.T + (IK_DAMPING ** 2) * eye3
            j_pinv = j_arm.T @ np.linalg.inv(jjt)
            null_proj = eye4 - j_pinv @ j_arm

            dq = j_pinv @ err_world + IK_NULLSPACE_WEIGHT * (null_proj @ (q_pref - q))
            q = _clamp_arm_q(self.model, jnt_ids, q + dq, side)

        self.q_arm[side] = q.copy()
        return q

    def on_key(self, keycode: int) -> None:
        if keycode in (ord("R"), ord("r")):
            for side in ("left", "right"):
                self.q_arm[side] = NEUTRAL_ARM_Q[side].copy()
                self.ros_node.targets_norm[side] = self._fk_normalized(side, self.q_arm[side])

    def step(self, log: bool = False) -> dict[str, float]:
        self._executor.spin_once(timeout_sec=0.0)

        now = time.monotonic()
        dt_wall = float(np.clip(now - self._last_wall, 0.005, 0.10))
        self._last_wall = now

        targets_norm, active = self.ros_node.get_state()
        max_delta = MAX_ARM_RATE * dt_wall

        arm_targets: dict[str, float] = {}
        for side, joint_names in (("left", LEFT_ARM_JOINTS), ("right", RIGHT_ARM_JOINTS)):
            if active[side]:
                target_pos_t = self._sanitize_target_torso(side, targets_norm[side])
                q_sol = self._solve_arm_ik(side, target_pos_t)
            else:
                q_sol = self.q_arm[side]

            for i, jname in enumerate(joint_names):
                diff = float(q_sol[i]) - float(self.smoothed_arms[side][i])
                self.smoothed_arms[side][i] += float(np.clip(diff, -max_delta, max_delta))
                arm_targets[jname] = float(self.smoothed_arms[side][i])

        if log:
            lp, lr, ly, le = [math.degrees(v) for v in self.smoothed_arms["left"]]
            rp, rr, ry, re = [math.degrees(v) for v in self.smoothed_arms["right"]]
            l_st = "ACT" if active["left"] else "FIG"
            r_st = "ACT" if active["right"] else "FIG"
            print(
                f"[BRAS] G[{l_st}] P:{lp:.0f} R:{lr:.0f} Y:{ly:.0f} E:{le:.0f} | "
                f"D[{r_st}] P:{rp:.0f} R:{rr:.0f} Y:{ry:.0f} E:{re:.0f}",
                flush=True,
            )

        return arm_targets

    def close(self) -> None:
        try:
            self._executor.remove_node(self.ros_node)
            self._executor.shutdown()
        except Exception:
            pass
        try:
            if rclpy.ok():
                self.ros_node.destroy_node()
        except Exception:
            pass