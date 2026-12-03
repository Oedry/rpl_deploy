import math
import os
import sys
import time

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/dist-packages",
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

MAX_ARM_RATE = 2.0          # rad/s : mouvement fluide sans desequilibrer la base
TARGET_EMA_ALPHA = 0.25     # lissage anti-saut MediaPipe
MAX_REACH_RATIO = 0.92      # evite la singularite coude tendu a 100%
SIGNAL_WARN_SEC = 0.85
IK_ITERATIONS = 26
IK_DAMPING = 0.03
IK_ELBOW_WEIGHT = 0.55
IK_NULLSPACE_WEIGHT = 0.22


class ArmPoseSubscriber(Node):
    """Ecoute les positions 3D du poignet et du coude sur /arm_pose/{left,right}/real_xyz_m."""

    def __init__(self, initial_wrist_norm: dict[str, np.ndarray], initial_elbow_norm: dict[str, np.ndarray]):
        super().__init__("mujoco_manip_bras_controller")

        self.raw_wrist_norm = {
            "left": initial_wrist_norm["left"].copy(),
            "right": initial_wrist_norm["right"].copy(),
        }
        self.raw_elbow_norm = {
            "left": initial_elbow_norm["left"].copy(),
            "right": initial_elbow_norm["right"].copy(),
        }
        self.wrist_offset = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64),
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
        if norm_r > MAX_REACH_RATIO:
            w_norm *= MAX_REACH_RATIO / norm_r

        self.raw_wrist_norm[side] = (
            (1.0 - TARGET_EMA_ALPHA) * self.raw_wrist_norm[side] + TARGET_EMA_ALPHA * w_norm
        )

        if len(msg.data) >= 6:
            e_m = np.array([float(msg.data[3]), float(msg.data[4]), float(msg.data[5])], dtype=np.float64)
            if np.all(np.isfinite(e_m)) and float(np.linalg.norm(e_m)) > 1e-4:
                e_norm = e_m / OPERATOR_ARM_REACH_M
                self.raw_elbow_norm[side] = (
                    (1.0 - TARGET_EMA_ALPHA) * self.raw_elbow_norm[side] + TARGET_EMA_ALPHA * e_norm
                )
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
        if norm_r > MAX_REACH_RATIO:
            vec *= MAX_REACH_RATIO / norm_r

        self.raw_wrist_norm[side] = (
            (1.0 - TARGET_EMA_ALPHA) * self.raw_wrist_norm[side] + TARGET_EMA_ALPHA * vec
        )
        self.has_elbow[side] = False
        self.last_seen[side] = now

    def get_state(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, bool], dict[str, bool], dict[str, bool]]:
        now = time.monotonic()
        w_copy = {}
        e_copy = {}
        for s in ("left", "right"):
            w = self.raw_wrist_norm[s] + self.wrist_offset[s]
            nw = float(np.linalg.norm(w))
            if nw > MAX_REACH_RATIO:
                w = w * (MAX_REACH_RATIO / nw)
            w_copy[s] = w
            e_copy[s] = self.raw_elbow_norm[s].copy()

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


class ManipBrasController:
    """Controleur IK cartesien 2-points coherent (Coude analytique + Poignet, 4 DDL/bras)."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.ik_data = mujoco.MjData(model)
        self._last_wall = time.monotonic()
        self._calib_job: tuple[float, int] | None = None
        self.calibrated = False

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
        self.elbow_straight_q: dict[str, float] = {}
        self.elbow_bent90_q: dict[str, float] = {}
        self.elbow_bounds: dict[str, tuple[float, float]] = {}
        self.neutral_arm_q: dict[str, np.ndarray] = {}
        self._calibrate_kinematics()

        self.q_arm = {
            "left": self.neutral_arm_q["left"].copy(),
            "right": self.neutral_arm_q["right"].copy(),
        }
        self.smoothed_arms = {
            "left": self.neutral_arm_q["left"].copy(),
            "right": self.neutral_arm_q["right"].copy(),
        }

        self.neutral_wrist_norm: dict[str, np.ndarray] = {}
        self.neutral_elbow_norm: dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            self.neutral_wrist_norm[side], self.neutral_elbow_norm[side] = self._fk_normalized(
                side, self.neutral_arm_q[side]
            )

        if not rclpy.ok():
            rclpy.init()
        self.ros_node = ArmPoseSubscriber(self.neutral_wrist_norm, self.neutral_elbow_norm)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.ros_node)

        print(
            f"[BRAS] Pret (portee G={self.arm_reach_m['left']*100:.1f}cm, D={self.arm_reach_m['right']*100:.1f}cm, "
            f"coude neutre={math.degrees(self.elbow_bent90_q['left']):.0f}deg, "
            f"coude tendu={math.degrees(self.elbow_straight_q['left']):.0f}deg). "
            "Appuyez sur B pour calibrer le neutre.",
            flush=True,
        )

    def _reset_ik_data_base(self) -> None:
        self.ik_data.qpos[:] = self.model.qpos0[:]
        self.ik_data.qpos[0:7] = (0.0, 0.0, 0.80, 1.0, 0.0, 0.0, 0.0)
        for side, q_n in self.neutral_arm_q.items():
            for adr, val in zip(self.arm_qpos_adrs[side], q_n):
                self.ik_data.qpos[adr] = float(val)

    def _calibrate_kinematics(self) -> None:
        for side in ("left", "right"):
            j_el = self.arm_jnt_ids[side][3]
            el_low = float(self.model.jnt_range[j_el, 0])
            el_high = float(self.model.jnt_range[j_el, 1])
            if el_low >= el_high:
                el_low, el_high = -1.57, 1.57

            best_straight_q = 0.0
            best_dist = -1.0
            best_bent_q = 0.0
            best_bent_score = -1e9
            best_l1 = 0.22
            best_l2 = 0.22

            for q_el in np.linspace(el_low, el_high, 61):
                self._reset_ik_data_base()
                for adr, val in zip(self.arm_qpos_adrs[side], (0.0, 0.0, 0.0, float(q_el))):
                    self.ik_data.qpos[adr] = val
                mujoco.mj_kinematics(self.model, self.ik_data)
                mujoco.mj_comPos(self.model, self.ik_data)

                p_torso = self.ik_data.xpos[self.torso_body_id]
                r_torso = self.ik_data.xmat[self.torso_body_id].reshape(3, 3)
                p_sh_t = r_torso.T @ (self.ik_data.xpos[self.shoulder_body_ids[side]] - p_torso)
                p_el_t = r_torso.T @ (self.ik_data.xpos[self.elbow_body_ids[side]] - p_torso)
                p_wr_t = r_torso.T @ (self.ik_data.xpos[self.wrist_body_ids[side]] - p_torso)

                v_up = p_el_t - p_sh_t
                v_fo = p_wr_t - p_el_t
                l1 = float(np.linalg.norm(v_up))
                l2 = float(np.linalg.norm(v_fo))
                dist = float(np.linalg.norm(p_wr_t - p_sh_t))

                if dist > best_dist:
                    best_dist = dist
                    best_straight_q = float(q_el)
                    best_l1 = max(l1, 0.14)
                    best_l2 = max(l2, 0.14)
                    self.shoulder_origin_torso[side] = p_sh_t.copy()

                orth = abs(float(np.dot(v_up, v_fo))) / max(l1 * l2, 1e-4)
                score = float(v_fo[0]) - 0.5 * l2 * orth
                if score > best_bent_score:
                    best_bent_score = score
                    best_bent_q = float(q_el)

            self.upper_arm_m[side] = best_l1
            self.forearm_m[side] = best_l2
            self.arm_reach_m[side] = best_l1 + best_l2
            self.elbow_straight_q[side] = best_straight_q
            self.elbow_bent90_q[side] = best_bent_q

            if best_bent_q >= best_straight_q:
                self.elbow_bounds[side] = (max(el_low, best_straight_q + 0.08), el_high)
            else:
                self.elbow_bounds[side] = (el_low, min(el_high, best_straight_q - 0.08))

            roll_sign = 1.0 if side == "left" else -1.0
            self.neutral_arm_q[side] = np.array(
                [-0.05, roll_sign * 0.18, 0.0, best_bent_q], dtype=np.float64
            )

    def _clamp_arm_q(self, q: np.ndarray, side: str) -> np.ndarray:
        out = q.copy()
        jnt_ids = self.arm_jnt_ids[side]
        for i, jnt_id in enumerate(jnt_ids):
            low = float(self.model.jnt_range[jnt_id, 0])
            high = float(self.model.jnt_range[jnt_id, 1])

            if i == 0:  # shoulder_pitch : leve vers l'avant (negatif), pas en arriere
                high = min(high, 0.10)
            elif i == 1:  # shoulder_roll : empeche le passage en T-pose a 90 deg
                if side == "left":
                    low = max(low, 0.02)
                    high = min(high, 0.85)
                else:
                    low = max(low, -0.85)
                    high = min(high, -0.02)
            elif i == 2:  # shoulder_yaw : evite le repli dans le buste
                low = max(low, -0.65)
                high = min(high, 0.65)
            elif i == 3:  # elbow_joint : garde une legere flexion anti-singularite
                el_lo, el_hi = self.elbow_bounds[side]
                low = max(low, el_lo)
                high = min(high, el_hi)

            if low < high:
                out[i] = float(np.clip(out[i], low, high))
        return out

    def _fk_normalized(self, side: str, q_side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._reset_ik_data_base()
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

    def start_neutral_calibration(self, duration: float = 3.0) -> None:
        sec = max(1, int(math.ceil(duration)))
        self._calib_job = (time.monotonic() + float(duration), sec)
        print(
            f"[Calib Bras] Tenez la pose neutre (bras le long du buste, avant-bras a 90 deg devant) -> capture dans {sec}...",
            flush=True,
        )

    def _poll_calibration(self) -> None:
        if self._calib_job is None:
            return
        deadline, last_sec = self._calib_job
        now = time.monotonic()
        rem = deadline - now
        if rem > 0.0:
            cur_sec = int(math.ceil(rem))
            if cur_sec < last_sec:
                self._calib_job = (deadline, cur_sec)
                print(f"[Calib Bras] {cur_sec}...", flush=True)
            return

        self._calib_job = None
        msgs = []
        any_ok = False
        for side in ("left", "right"):
            seen = self.ros_node.last_seen[side] > 0.0 and (now - self.ros_node.last_seen[side]) <= SIGNAL_WARN_SEC
            if seen:
                self.ros_node.wrist_offset[side] = self.neutral_wrist_norm[side] - self.ros_node.raw_wrist_norm[side]
                self.q_arm[side] = self.neutral_arm_q[side].copy()
                msgs.append(f"{side}: OK")
                any_ok = True
            else:
                msgs.append(f"{side}: signal camera absent")
        if any_ok:
            self.calibrated = True
        print("[Calib Bras] Neutre capture -> " + " | ".join(msgs), flush=True)

    def reset_calibration(self) -> None:
        self._calib_job = None
        self.calibrated = False
        for side in ("left", "right"):
            self.ros_node.wrist_offset[side] = np.zeros(3, dtype=np.float64)
            self.q_arm[side] = self.neutral_arm_q[side].copy()
        print("[Calib Bras] Reinitialisation -> retour en posture neutre (appuyez sur B pour recalibrer).", flush=True)

    def _sanitize_targets_torso(
        self, side: str, wrist_norm: np.ndarray, elbow_norm: np.ndarray, use_elbow: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        p_sh = self.shoulder_origin_torso[side]
        l1 = self.upper_arm_m[side]
        l2 = self.forearm_m[side]
        reach = l1 + l2

        p_w = p_sh + reach * wrist_norm

        # Garde-fou anti-collision avec le torse / mat central
        if p_w[0] < 0.16 and abs(p_w[1]) < 0.16 and -0.38 < p_w[2] < 0.28:
            p_w[0] = 0.17

        if side == "left":
            p_w[1] = max(float(p_w[1]), 0.02)
        else:
            p_w[1] = min(float(p_w[1]), -0.02)

        # Plafonnement de la portee avant pour eviter singularite et basculement
        v_sw = p_w - p_sh
        d = float(np.linalg.norm(v_sw))
        d_min = max(abs(l1 - l2) + 0.04, 0.14)
        d_max = MAX_REACH_RATIO * reach
        if d < 1e-5:
            u_sw = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            d = d_min
        else:
            u_sw = v_sw / d
            d = float(np.clip(d, d_min, d_max))
        p_w = p_sh + d * u_sw

        # Calcul analytique exact du coude sur le cercle cinematique (loi des cosinus)
        a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
        h = math.sqrt(max(0.0, l1 * l1 - a * a))

        roll_sign = 1.0 if side == "left" else -1.0
        v_anat = np.array([0.0, roll_sign * 0.32, -1.0], dtype=np.float64)
        v_anat /= float(np.linalg.norm(v_anat))

        if use_elbow and float(np.linalg.norm(elbow_norm)) > 1e-4:
            v_cam = elbow_norm / float(np.linalg.norm(elbow_norm))
            v_dir = 0.72 * v_anat + 0.28 * v_cam
        else:
            v_dir = v_anat

        v_perp = v_dir - float(np.dot(v_dir, u_sw)) * u_sw
        n_perp = float(np.linalg.norm(v_perp))
        if n_perp > 1e-5:
            u_n = v_perp / n_perp
        else:
            u_n = np.array([0.0, roll_sign, 0.0], dtype=np.float64)

        p_e = p_sh + a * u_sw + h * u_n
        return p_w, p_e

    def _dynamic_posture_pref(self, side: str, wrist_norm: np.ndarray) -> np.ndarray:
        ext_ratio = float(np.linalg.norm(wrist_norm))
        roll_sign = 1.0 if side == "left" else -1.0
        q_pref = self.neutral_arm_q[side].copy()

        # L'epaule pivote vers l'avant (pitch negatif) quand la main avance ou monte
        q_pref[0] = float(np.clip(-1.45 * max(wrist_norm[0], 0.0) - 0.85 * max(wrist_norm[2] + 0.35, 0.0), -2.1, 0.05))

        # Roulis d'epaule modere (reste proche du buste, pas de T-pose)
        lat_excess = max(0.0, abs(float(wrist_norm[1])) - 0.18)
        q_pref[1] = roll_sign * float(np.clip(0.18 + 0.75 * lat_excess, 0.12, 0.75))
        q_pref[2] = 0.0

        # Le coude se deplie progressivement vers l'extension quand la main s'eloigne
        alpha_ext = float(np.clip((ext_ratio - 0.58) / (MAX_REACH_RATIO - 0.58), 0.0, 1.0))
        q_pref[3] = (1.0 - alpha_ext) * self.elbow_bent90_q[side] + alpha_ext * self.elbow_straight_q[side]
        return self._clamp_arm_q(q_pref, side)

    def _run_ik_pass(
        self,
        q_init: np.ndarray,
        side: str,
        target_wrist_torso: np.ndarray,
        target_elbow_torso: np.ndarray,
        q_pref: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        self._reset_ik_data_base()
        q = self._clamp_arm_q(q_init, side)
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
            err_e = (p_torso + r_torso @ target_elbow_torso) - self.ik_data.xpos[elbow_bid]
            err_w_norm = float(np.linalg.norm(err_w))
            if err_w_norm < 1e-4 and float(np.linalg.norm(err_e)) < 1e-3:
                break

            jacp_w.fill(0.0)
            mujoco.mj_jacBody(self.model, self.ik_data, jacp_w, None, wrist_bid)
            j_w = jacp_w[:, dof_adrs]

            jacp_e.fill(0.0)
            mujoco.mj_jacBody(self.model, self.ik_data, jacp_e, None, elbow_bid)
            j_e = jacp_e[:, dof_adrs]

            j_aug = np.vstack((j_w, IK_ELBOW_WEIGHT * j_e))
            err_aug = np.concatenate((err_w, IK_ELBOW_WEIGHT * err_e))
            jtj = j_aug.T @ j_aug + (IK_DAMPING ** 2) * eye4
            dq = np.linalg.solve(jtj, j_aug.T @ err_aug + IK_NULLSPACE_WEIGHT * (q_pref - q))

            dq = np.clip(dq, -0.25, 0.25)
            q = self._clamp_arm_q(q + dq, side)

        return q, err_w_norm

    def _solve_arm_ik(
        self, side: str, target_wrist_t: np.ndarray, target_elbow_t: np.ndarray, wrist_norm: np.ndarray
    ) -> np.ndarray:
        q_pref = self._dynamic_posture_pref(side, wrist_norm)
        q_curr, err_curr = self._run_ik_pass(
            self.q_arm[side], side, target_wrist_t, target_elbow_t, q_pref
        )
        q_fresh, err_fresh = self._run_ik_pass(
            q_pref, side, target_wrist_t, target_elbow_t, q_pref
        )

        # Choisit la branche plus proche de la posture anatomique naturelle
        cost_curr = err_curr + 0.04 * float(np.linalg.norm(q_curr - q_pref))
        cost_fresh = err_fresh + 0.04 * float(np.linalg.norm(q_fresh - q_pref))
        if cost_fresh + 0.005 < cost_curr:
            q_curr = q_fresh

        self.q_arm[side] = q_curr.copy()
        return q_curr

    def on_key(self, keycode: int) -> None:
        if keycode in (ord("B"), ord("b")):
            self.start_neutral_calibration(3.0)
        elif keycode in (ord("R"), ord("r")):
            self.reset_calibration()

    def step(self, log: bool = False) -> dict[str, float]:
        for _ in range(10):
            self._executor.spin_once(timeout_sec=0.0)

        self._poll_calibration()

        now = time.monotonic()
        dt_wall = float(np.clip(now - self._last_wall, 0.005, 0.10))
        self._last_wall = now

        wrist_norm, elbow_norm, active, is_metric, has_elbow = self.ros_node.get_state()
        max_delta = MAX_ARM_RATE * dt_wall

        arm_targets: dict[str, float] = {}
        for side, joint_names in (("left", LEFT_ARM_JOINTS), ("right", RIGHT_ARM_JOINTS)):
            if self.calibrated and active[side]:
                w_n = wrist_norm[side]
                e_n = elbow_norm[side]
                t_w, t_e = self._sanitize_targets_torso(side, w_n, e_n, has_elbow[side])
                q_sol = self._solve_arm_ik(side, t_w, t_e, w_n)
            else:
                q_sol = self.neutral_arm_q[side]

            for i, jname in enumerate(joint_names):
                diff = float(q_sol[i]) - float(self.smoothed_arms[side][i])
                self.smoothed_arms[side][i] += float(np.clip(diff, -max_delta, max_delta))
                arm_targets[jname] = float(self.smoothed_arms[side][i])

        if log:
            lp, lr, ly, le = [math.degrees(v) for v in self.smoothed_arms["left"]]
            rp, rr, ry, re = [math.degrees(v) for v in self.smoothed_arms["right"]]
            l_st = ("2PT" if (is_metric["left"] and has_elbow["left"]) else "1PT") if (self.calibrated and active["left"]) else "NEU"
            r_st = ("2PT" if (is_metric["right"] and has_elbow["right"]) else "1PT") if (self.calibrated and active["right"]) else "NEU"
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