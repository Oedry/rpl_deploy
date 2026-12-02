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

OPERATOR_ARM_REACH_M = 0.53

NEUTRAL_ARM_Q = {
    "left":  np.array([-0.08,  0.16, 0.0, 1.25], dtype=np.float64),
    "right": np.array([-0.08, -0.16, 0.0, 1.25], dtype=np.float64),
}

POSTURE_PREF_BENT_Q = {
    "left":  np.array([-0.30,  0.22, 0.0, 0.90], dtype=np.float64),
    "right": np.array([-0.30, -0.22, 0.0, 0.90], dtype=np.float64),
}

MAX_ARM_RATE = 7.0          # rad/s
SIGNAL_WARN_SEC = 0.85
IK_ITERATIONS = 18
IK_DAMPING = 0.03
IK_ELBOW_WEIGHT = 0.65
IK_NULLSPACE_WEIGHT = 0.08


class ArmPoseSubscriber(Node):
    """Écoute les positions 3D normalisées du poignet ET du coude sur /arm_pose/{left,right}/real_xyz_m."""

    def __init__(self, initial_wrist_norm: dict[str, np.ndarray], initial_elbow_norm: dict[str, np.ndarray]):
        super().__init__("mujoco_manip_bras_controller")

        self.wrist_norm = {
            "left": initial_wrist_norm["left"].copy(),
            "right": initial_wrist_norm["right"].copy(),
        }
        self.elbow_norm = {
            "left": initial_elbow_norm["left"].copy(),
            "right": initial_elbow_norm["right"].copy(),
        }
        self.has_elbow = {"left": True, "right": True}
        self.last_seen = {"left": 0.0, "right": 0.0}
        self.last_real_seen = {"left": 0.0, "right": 0.0}

        self.create_subscription(
            Float64MultiArray, "/arm_pose/left/real_xyz_m", lambda msg: self._on_real_xyz("left", msg), 10
        )
        self.create_subscription(
            Float64MultiArray, "/arm_pose/right/real_xyz_m", lambda msg: self._on_real_xyz("right", msg), 10
        )
        self.create_subscription(
            Float64MultiArray, "/arm_pose/left/target_xyz", lambda msg: self._on_target_norm("left", msg), 10
        )
        self.create_subscription(
            Float64MultiArray, "/arm_pose/right/target_xyz", lambda msg: self._on_target_norm("right", msg), 10
        )

    def _on_real_xyz(self, side: str, msg: Float64MultiArray) -> None:
        if len(msg.data) < 3:
            return
        w_m = np.array([float(msg.data[0]), float(msg.data[1]), float(msg.data[2])], dtype=np.float64)
        if not np.all(np.isfinite(w_m)):
            return

        w_norm = w_m / OPERATOR_ARM_REACH_M
        norm_r = float(np.linalg.norm(w_norm))
        if norm_r > 0.98:
            w_norm *= 0.98 / norm_r

        self.wrist_norm[side] = w_norm

        if len(msg.data) >= 6:
            e_m = np.array([float(msg.data[3]), float(msg.data[4]), float(msg.data[5])], dtype=np.float64)
            if np.all(np.isfinite(e_m)) and float(np.linalg.norm(e_m)) > 1e-4:
                self.elbow_norm[side] = e_m / OPERATOR_ARM_REACH_M
                self.has_elbow[side] = True
        else:
            self.has_elbow[side] = False

        now = time.monotonic()
        self.last_real_seen[side] = now
        self.last_seen[side] = now

    def _on_target_norm(self, side: str, msg: Float64MultiArray) -> None:
        now = time.monotonic()
        if (now - self.last_real_seen[side]) <= SIGNAL_WARN_SEC:
            return
        if len(msg.data) < 3:
            return
        vec = np.array([float(msg.data[0]), float(msg.data[1]), float(msg.data[2])], dtype=np.float64)
        if not np.all(np.isfinite(vec)):
            return
        norm_r = float(np.linalg.norm(vec))
        if norm_r > 0.98:
            vec *= 0.98 / norm_r

        self.wrist_norm[side] = vec
        self.has_elbow[side] = False
        self.last_seen[side] = now

    def get_state(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, bool], dict[str, bool], dict[str, bool]]:
        now = time.monotonic()
        w_copy = {s: self.wrist_norm[s].copy() for s in ("left", "right")}
        e_copy = {s: self.elbow_norm[s].copy() for s in ("left", "right")}
        active = {
            s: (self.last_seen[s] > 0.0 and (now - self.last_seen[s]) <= SIGNAL_WARN_SEC)
            for s in ("left", "right")
        }
        is_metric = {
            s: (self.last_real_seen[s] > 0.0 and (now - self.last_real_seen[s]) <= SIGNAL_WARN_SEC)
            for s in ("left", "right")
        }
        has_el = {s: self.has_elbow[s] for s in ("left", "right")}
        return w_copy, e_copy, active, is_metric, has_el


def _clamp_arm_q(
    model: mujoco.MjModel,
    jnt_ids: list[int],
    q: np.ndarray,
    side: str,
    target_in_front: bool = True,
) -> np.ndarray:
    out = q.copy()
    for i, jnt_id in enumerate(jnt_ids):
        low = float(model.jnt_range[jnt_id, 0])
        high = float(model.jnt_range[jnt_id, 1])

        if i == 0:  # shoulder_pitch
            high = min(high, 0.25 if target_in_front else 0.70)
        elif i == 1:  # shoulder_roll
            if side == "left":
                low = max(low, -0.05)
                high = min(high, 2.20)
            else:
                low = max(low, -2.20)
                high = min(high, 0.05)
        elif i == 2:  # shoulder_yaw
            low = max(low, -1.25)
            high = min(high, 1.25)
        elif i == 3:  # elbow_joint (0.5*pi = bras tendu)
            high = min(high, 0.5 * math.pi + 0.04)

        if low < high:
            out[i] = float(np.clip(out[i], low, high))
    return out


class ManipBrasController:
    """Contrôleur IK cartésien 2-points (Coude + Poignet, 4 DDL/bras) dans le repère du torse."""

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

        sh_left_id = int(model.jnt_bodyid[self.arm_jnt_ids["left"][0]])
        self.torso_body_id = int(model.body_parentid[sh_left_id])

        self.shoulder_body_ids = {
            "left": int(model.jnt_bodyid[self.arm_jnt_ids["left"][0]]),
            "right": int(model.jnt_bodyid[self.arm_jnt_ids["right"][0]]),
        }
        self.elbow_body_ids = {
            "left": int(model.jnt_bodyid[self.arm_jnt_ids["left"][3]]),
            "right": int(model.jnt_bodyid[self.arm_jnt_ids["right"][3]]),
        }
        self.wrist_body_ids = {}
        for side in ("left", "right"):
            wrist_jnt = self.joint_name_to_id.get(f"{side}_wrist_roll_joint", -1)
            if wrist_jnt >= 0:
                self.wrist_body_ids[side] = int(model.jnt_bodyid[wrist_jnt])
            else:
                self.wrist_body_ids[side] = self.elbow_body_ids[side]

        self.shoulder_origin_torso: dict[str, np.ndarray] = {}
        self.upper_arm_m: dict[str, float] = {}
        self.forearm_m: dict[str, float] = {}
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

        init_w, init_e = {}, {}
        for side in ("left", "right"):
            init_w[side], init_e[side] = self._fk_normalized(side, self.q_arm[side])

        if not rclpy.ok():
            rclpy.init()
        self.ros_node = ArmPoseSubscriber(init_w, init_e)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.ros_node)

        print(
            f"[BRAS] Contrôleur IK 2-points (Coude+Poignet) actif "
            f"(portée G={self.arm_reach_m['left']*100:.1f}cm, D={self.arm_reach_m['right']*100:.1f}cm).",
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
        for side in ("left", "right"):
            straight_q = [0.0, 0.0, 0.0, 0.5 * math.pi]
            for adr, val in zip(self.arm_qpos_adrs[side], straight_q):
                self.ik_data.qpos[adr] = val
        mujoco.mj_kinematics(self.model, self.ik_data)
        mujoco.mj_comPos(self.model, self.ik_data)

        p_torso = self.ik_data.xpos[self.torso_body_id].copy()
        r_torso = self.ik_data.xmat[self.torso_body_id].reshape(3, 3).copy()

        for side in ("left", "right"):
            p_sh_t = r_torso.T @ (self.ik_data.xpos[self.shoulder_body_ids[side]] - p_torso)
            p_el_t = r_torso.T @ (self.ik_data.xpos[self.elbow_body_ids[side]] - p_torso)
            p_wr_t = r_torso.T @ (self.ik_data.xpos[self.wrist_body_ids[side]] - p_torso)
            self.shoulder_origin_torso[side] = p_sh_t
            l1 = max(float(np.linalg.norm(p_el_t - p_sh_t)), 0.14)
            l2 = max(float(np.linalg.norm(p_wr_t - p_el_t)), 0.14)
            self.upper_arm_m[side] = l1
            self.forearm_m[side] = l2
            self.arm_reach_m[side] = l1 + l2

    def _fk_normalized(self, side: str, q_side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._reset_ik_data_neutral()
        for adr, val in zip(self.arm_qpos_adrs[side], q_side):
            self.ik_data.qpos[adr] = float(val)
        mujoco.mj_kinematics(self.model, self.ik_data)
        mujoco.mj_comPos(self.model, self.ik_data)

        p_torso = self.ik_data.xpos[self.torso_body_id]
        r_torso = self.ik_data.xmat[self.torso_body_id].reshape(3, 3)
        p_el_t = r_torso.T @ (self.ik_data.xpos[self.elbow_body_ids[side]] - p_torso)
        p_wr_t = r_torso.T @ (self.ik_data.xpos[self.wrist_body_ids[side]] - p_torso)
        reach = self.arm_reach_m[side]
        return (
            (p_wr_t - self.shoulder_origin_torso[side]) / reach,
            (p_el_t - self.shoulder_origin_torso[side]) / reach,
        )

    def _sanitize_targets_torso(
        self, side: str, wrist_norm: np.ndarray, elbow_norm: np.ndarray, use_elbow: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        p_sh = self.shoulder_origin_torso[side]
        reach = self.arm_reach_m[side]
        p_w = p_sh + reach * wrist_norm

        if p_w[0] < 0.11 and abs(p_w[1]) < 0.115 and -0.32 < p_w[2] < 0.24:
            p_w[0] = 0.12

        if side == "left":
            p_w[1] = max(float(p_w[1]), -0.02)
        else:
            p_w[1] = min(float(p_w[1]), 0.02)

        if not use_elbow:
            return p_w, None

        v_el = reach * elbow_norm
        n_el = float(np.linalg.norm(v_el))
        if n_el > 1e-4:
            p_e = p_sh + (self.upper_arm_m[side] / n_el) * v_el
        else:
            p_e = p_sh + np.array([0.0, 0.0, -self.upper_arm_m[side]], dtype=np.float64)

        if side == "left":
            p_e[1] = max(float(p_e[1]), 0.02)
        else:
            p_e[1] = min(float(p_e[1]), -0.02)

        return p_w, p_e

    def _dynamic_posture_pref(self, side: str, wrist_norm: np.ndarray) -> np.ndarray:
        ext_ratio = float(np.linalg.norm(wrist_norm))
        q_pref = POSTURE_PREF_BENT_Q[side].copy()
        q_pref[0] = float(np.clip(-1.35 * wrist_norm[0] - 0.65 * max(wrist_norm[2], 0.0), -2.2, 0.15))
        alpha_ext = float(np.clip((ext_ratio - 0.60) / 0.32, 0.0, 1.0))
        q_pref[3] = (1.0 - alpha_ext) * q_pref[3] + alpha_ext * (0.5 * math.pi)
        return q_pref

    def _run_ik_pass(
        self,
        q_init: np.ndarray,
        side: str,
        target_wrist_torso: np.ndarray,
        target_elbow_torso: np.ndarray | None,
        q_pref: np.ndarray,
        target_in_front: bool,
    ) -> tuple[np.ndarray, float]:
        self._reset_ik_data_neutral()
        q = _clamp_arm_q(self.model, self.arm_jnt_ids[side], q_init, side, target_in_front)
        jnt_ids = self.arm_jnt_ids[side]
        qpos_adrs = self.arm_qpos_adrs[side]
        dof_adrs = self.arm_dof_adrs[side]
        wrist_bid = self.wrist_body_ids[side]
        elbow_bid = self.elbow_body_ids[side]

        jacp_w = np.zeros((3, self.model.nv), dtype=np.float64)
        jacp_e = np.zeros((3, self.model.nv), dtype=np.float64)
        eye4 = np.eye(4, dtype=np.float64)
        err_w_norm = 1.0

        for _ in range(IK_ITERATIONS):
            for adr, val in zip(qpos_adrs, q):
                self.ik_data.qpos[adr] = float(val)

            mujoco.mj_kinematics(self.model, self.ik_data)
            mujoco.mj_comPos(self.model, self.ik_data)

            p_torso = self.ik_data.xpos[self.torso_body_id]
            r_torso = self.ik_data.xmat[self.torso_body_id].reshape(3, 3)

            err_w = (p_torso + r_torso @ target_wrist_torso) - self.ik_data.xpos[wrist_bid]
            err_w_norm = float(np.linalg.norm(err_w))

            jacp_w.fill(0.0)
            mujoco.mj_jacBody(self.model, self.ik_data, jacp_w, None, wrist_bid)
            j_w = jacp_w[:, dof_adrs]

            if target_elbow_torso is not None:
                err_e = (p_torso + r_torso @ target_elbow_torso) - self.ik_data.xpos[elbow_bid]
                if err_w_norm < 1e-4 and float(np.linalg.norm(err_e)) < 1e-3:
                    break

                jacp_e.fill(0.0)
                mujoco.mj_jacBody(self.model, self.ik_data, jacp_e, None, elbow_bid)
                j_e = jacp_e[:, dof_adrs]

                j_aug = np.vstack((j_w, IK_ELBOW_WEIGHT * j_e))
                err_aug = np.concatenate((err_w, IK_ELBOW_WEIGHT * err_e))
                jtj = j_aug.T @ j_aug + (IK_DAMPING ** 2) * eye4
                dq = np.linalg.solve(jtj, j_aug.T @ err_aug + 0.02 * (q_pref - q))
            else:
                if err_w_norm < 1e-4:
                    break
                jtj = j_w.T @ j_w + (IK_DAMPING ** 2) * eye4
                dq = np.linalg.solve(jtj, j_w.T @ err_w + IK_NULLSPACE_WEIGHT * (q_pref - q))

            dq = np.clip(dq, -0.30, 0.30)
            q = _clamp_arm_q(self.model, jnt_ids, q + dq, side, target_in_front)

        return q, err_w_norm

    def _solve_arm_ik(
        self, side: str, target_wrist_t: np.ndarray, target_elbow_t: np.ndarray | None, wrist_norm: np.ndarray
    ) -> np.ndarray:
        target_in_front = bool(wrist_norm[0] >= -0.05)
        q_pref = self._dynamic_posture_pref(side, wrist_norm)

        q_curr, err_curr = self._run_ik_pass(
            self.q_arm[side], side, target_wrist_t, target_elbow_t, q_pref, target_in_front
        )

        if err_curr > 0.06:
            q_fresh, err_fresh = self._run_ik_pass(
                q_pref, side, target_wrist_t, target_elbow_t, q_pref, target_in_front
            )
            if err_fresh + 0.01 < err_curr:
                q_curr = q_fresh

        self.q_arm[side] = q_curr.copy()
        return q_curr

    def on_key(self, keycode: int) -> None:
        if keycode in (ord("R"), ord("r")):
            for side in ("left", "right"):
                self.q_arm[side] = NEUTRAL_ARM_Q[side].copy()
                w_n, e_n = self._fk_normalized(side, self.q_arm[side])
                self.ros_node.wrist_norm[side] = w_n
                self.ros_node.elbow_norm[side] = e_n
            print("[BRAS] Posture bras réinitialisée (neutre).", flush=True)

    def step(self, log: bool = False) -> dict[str, float]:
        for _ in range(10):
            self._executor.spin_once(timeout_sec=0.0)

        now = time.monotonic()
        dt_wall = float(np.clip(now - self._last_wall, 0.005, 0.10))
        self._last_wall = now

        wrist_norm, elbow_norm, active, is_metric, has_elbow = self.ros_node.get_state()
        max_delta = MAX_ARM_RATE * dt_wall

        arm_targets: dict[str, float] = {}
        for side, joint_names in (("left", LEFT_ARM_JOINTS), ("right", RIGHT_ARM_JOINTS)):
            if active[side]:
                w_n = wrist_norm[side]
                e_n = elbow_norm[side]
                t_w, t_e = self._sanitize_targets_torso(side, w_n, e_n, has_elbow[side])
                q_sol = self._solve_arm_ik(side, t_w, t_e, w_n)
            else:
                q_sol = self.q_arm[side]

            for i, jname in enumerate(joint_names):
                diff = float(q_sol[i]) - float(self.smoothed_arms[side][i])
                self.smoothed_arms[side][i] += float(np.clip(diff, -max_delta, max_delta))
                arm_targets[jname] = float(self.smoothed_arms[side][i])

        if log:
            lp, lr, ly, le = [math.degrees(v) for v in self.smoothed_arms["left"]]
            rp, rr, ry, re = [math.degrees(v) for v in self.smoothed_arms["right"]]
            l_st = ("2PT" if (is_metric["left"] and has_elbow["left"]) else "1PT") if active["left"] else "FIG"
            r_st = ("2PT" if (is_metric["right"] and has_elbow["right"]) else "1PT") if active["right"] else "FIG"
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