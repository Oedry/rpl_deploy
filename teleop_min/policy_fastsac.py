# PROVENANCE (mission M-PACK) : copié depuis rpl_deploy@ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4
#   deploy/deploy_real/policy_fastsac.py — adapté pour le package autonome teleop_min :
#   BODY_JOINT_NAMES en ligne (copié depuis deploy/deploy_mujoco/rpl_lane.py, même commit),
#   suppression des sys.path vers l'extérieur du package. Aucun import externe à teleop_min/.
# CHANGEMENTS (M5-fastsac) : fichier 100 % nouveau (deploy/deploy_real/policy_fastsac.py).
# Lane candidate FastSAC (holosoma g1-29dof-loco) derrière la MÊME interface que
# policy_homie.HomiePolicy (reset/step/lane/spawn_mujoco) -> branchable dans runtime.py
# et run_real.py SANS toucher au runtime ni à la lane homie (aucun fichier existant
# modifié ; seul run_real.py gagne un choix "--lane fastsac", voir son en-tête).
#
# CONTRAT fastsac_g1_29dof.onnx, 100 % SOURCÉ (clone amazon-far/holosoma,
# /tmp/holosoma/src/holosoma_inference/holosoma_cpp/) — AUCUNE valeur supposée :
#   - entrée unique "actor_obs" [1,100] float, sortie "action" [1,29] (vérifié ONNX).
#   - Composition des 100 dims = termes du groupe actor_obs concaténés en ordre
#     ALPHABÉTIQUE (src/observation.cpp:11 std::sort), history_length=1
#     (config/inference/g1-29dof-loco.yaml:111-112), dims/scalaires yaml:87-110 :
#       [0:29]  actions          = dernière action BRUTE (clip ±100) précédente, scale 1.0
#                                 (src/locomotion_policy.cpp:24 terms["actions"]=last_policy_action_)
#       [29:32] base_ang_vel     = gyro trame CORPS raw, scale 0.25 (yaml:102, policy.cpp:193)
#       [32]    command_ang_vel  = wz raw (rad/s), scale 1.0 (yaml:105, locomotion_policy.cpp:26)
#       [33:35] command_lin_vel  = (vx, vy) raw (m/s), scale 1.0 (yaml:104, :25) — PAS de
#                                 normalisation par command_ranges (réservé à contextual_velocity.cpp:282)
#       [35:37] cos_phase        = [cos p0, cos p1], scale 1.0 (locomotion_policy.cpp:29)
#       [37:66] dof_pos          = q - default_dof_angles, scale 1.0 (policy.cpp:197, yaml:106)
#       [66:95] dof_vel          = dq raw, scale 0.05 (yaml:107)
#       [95:98] projected_gravity= R(q)^T [0,0,-1], scale 1.0 (policy.cpp:200-208, yaml:103)
#       [98:100] sin_phase       = [sin p0, sin p1], scale 1.0 (locomotion_policy.cpp:28)
#   - Phase : p0=0, p1=π au reset (policy.cpp:178-179), avance de phase_dt = 2π/(rl_rate*
#     gait_period) = 2π/50 rad/tick AVANT l'obs (controller.cpp:131 update_phase_time
#     puis :148 policy_action), wrap [-π,π) (policy.cpp:359) ; si consigne nulle
#     (lin<0.01 et |wz|<0.01) phase forcée [π,π], au redémarrage phase=[0,π]
#     (locomotion_policy.cpp:52-60). rl_rate=50 Hz, gait_period=1.0 (yaml:115-119).
#   - Action : clip(raw, ±100) (policy.cpp:224) puis × policy_action_scale=0.25
#     (policy.cpp:247-250, yaml:116), puis q_target = default_dof_angles + scaled
#     (policy.cpp:332) -> action = OFFSET autour de la default pose, PAS une position absolue.
#   - Default pose 29 DDL (yaml:6-8 default_dof_angles, ordre dof_names = BODY_JOINT_NAMES) :
#     jambes (-0.312, 0, 0, 0.669, -0.363, 0)×2, waist (0,0,0),
#     bras G (0.2, 0.2, 0, 0.6, 0, 0, 0), bras D (0.2, -0.2, 0, 0.6, 0, 0, 0).
#   - kp/kd 29 DDL : lus dans les METADONNÉES ONNX (slot.kp/kd, policy.cpp:151-154),
#     identiques au joint_stiffness/joint_damping du yaml stair (mesuré, /tmp/inspect_onnx/report.json).
from __future__ import annotations  # §13 : compat Python 3.8

import ast
import os
from types import SimpleNamespace

import numpy as np

# Ordre contrat 29 DDL — copié depuis deploy/deploy_mujoco/rpl_lane.py::BODY_JOINT_NAMES
# (rpl_deploy @ c07d5fa, identique à l'ordre dof_names du contrat holosoma, vérifié)
BODY_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# --- contrat g1-29dof-loco (sources en en-tête) ---
NUM_OBS = 100          # 29+3+1+2+2+29+29+3+2
NUM_ACTIONS = 29
RL_RATE = 50.0         # yaml:115
GAIT_PERIOD = 1.0      # yaml:119
PHASE_DT = 2.0 * np.pi / (RL_RATE * GAIT_PERIOD)   # policy.cpp:180
ACTION_SCALE = 0.25    # yaml:116 policy_action_scale
ACTION_CLIP = 100.0    # policy.cpp:224
ANG_VEL_SCALE = 0.25   # yaml:102
DOF_VEL_SCALE = 0.05   # yaml:107
STAND_CMD_LIN = 0.01   # locomotion_policy.cpp:52
STAND_CMD_ANG = 0.01   # locomotion_policy.cpp:52

# default_dof_angles, g1-29dof-loco.yaml:6-8 (ordre dof_names == BODY_JOINT_NAMES, vérifié)
DEFAULT29 = np.array(
    (-0.312, 0.0, 0.0, 0.669, -0.363, 0.0) * 2
    + (0.0, 0.0, 0.0)
    + (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0)
    + (0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0),
    dtype=np.float32,
)
assert DEFAULT29.shape[0] == 29


def quat_rotate_inverse(q, v):
    # identique à rpl_lane.quat_rotate_inverse / policy.cpp:207 (R(q)^T v, q = w,x,y,z)
    w = q[0]
    qv = q[1:4]
    t = 2.0 * np.cross(qv, v)
    return (v - w * t + np.cross(qv, t)).astype(np.float32)


def check_gains(kps, kds) -> None:
    """§11 : bornes des gains lus dans l'ONNX : 0 < kp < 300, 0 <= kd < 20."""
    kps = np.asarray(kps, dtype=np.float64)
    kds = np.asarray(kds, dtype=np.float64)
    if not (np.all(kps > 0.0) and np.all(kps < 300.0)):
        raise RuntimeError(f"[FASTSAC] kp hors bornes (0, 300) : min={kps.min()} max={kps.max()}")
    if not (np.all(kds >= 0.0) and np.all(kds < 20.0)):
        raise RuntimeError(f"[FASTSAC] kd hors bornes [0, 20) : min={kds.min()} max={kds.max()}")


def load_onnx_metadata(sess) -> dict:
    """kp/kd/dof_names lus dans les métadonnées ONNX (contrat export holosoma).
    via onnxruntime (get_modelmeta().custom_metadata_map) — pas de dépendance onnx."""
    meta = sess.get_modelmeta().custom_metadata_map
    return {
        "kp": np.array(ast.literal_eval(meta["kp"]), dtype=np.float32),      # §11
        "kd": np.array(ast.literal_eval(meta["kd"]), dtype=np.float32),      # §11
        "dof_names": list(ast.literal_eval(meta["dof_names"])),               # §11
        "command_ranges": meta.get("command_ranges", ""),
    }


class FastsacPolicy:
    """Lane FastSAC g1-29dof-loco derrière l'interface HomiePolicy (reset/step/lane/spawn_mujoco)."""

    def __init__(self, policy_path: str, config: dict | None = None):
        import onnxruntime as ort

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("ORT_NUM_THREADS", "1")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(policy_path, sess_options=so, providers=["CPUExecutionProvider"])
        names = {i.name for i in self.sess.get_inputs()}
        assert names == {"actor_obs"}, f"[FASTSAC] contrat ONNX inattendu: {names}"
        self.in_name = "actor_obs"
        self.out_name = self.sess.get_outputs()[0].name
        assert self.sess.get_inputs()[0].shape[-1] == NUM_OBS, self.sess.get_inputs()[0].shape
        assert self.sess.get_outputs()[0].shape[-1] == NUM_ACTIONS, self.sess.get_outputs()[0].shape

        meta = load_onnx_metadata(self.sess)
        assert meta["dof_names"] == BODY_JOINT_NAMES, "ordre dof_names != contrat harness 29 DDL"
        self.kps29 = meta["kp"].copy()   # slot.kp (policy.cpp:151-154) — gains PD writer
        self.kds29 = meta["kd"].copy()
        assert self.kps29.shape == (29,) and self.kds29.shape == (29,)
        check_gains(self.kps29, self.kds29)   # §11 : bornes, refus de démarrer sinon

        self.default_angles = DEFAULT29.copy()
        self.lane = SimpleNamespace(default_angles=self.default_angles)  # interface runtime
        self.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)     # action BRUTE précédente
        self.phase = np.array([0.0, np.pi], dtype=np.float64)          # policy.cpp:178-179
        self.is_standing = False

    # ------------------------------------------------------------------ API dict
    def _wrap(self, p: float) -> float:
        # policy.cpp:359 : fmod(p + dt + π, 2π) - π  (wrap [-π, π))
        return float(np.fmod(p + np.pi, 2.0 * np.pi) - np.pi)

    def _update_phase(self, cmd):
        # ordre C++ : avance d'abord (controller.cpp:131), puis standing (locomotion_policy.cpp:48-60)
        self.phase[0] = self._wrap(self.phase[0] + PHASE_DT)
        self.phase[1] = self._wrap(self.phase[1] + PHASE_DT)
        lin_norm = float(np.hypot(cmd[0], cmd[1]))
        if lin_norm < STAND_CMD_LIN and abs(float(cmd[2])) < STAND_CMD_ANG:
            self.phase[0] = self.phase[1] = np.pi
            self.is_standing = True
        elif self.is_standing:
            self.phase[0] = 0.0
            self.phase[1] = np.pi
            self.is_standing = False

    def _obs(self, state: dict, cmd) -> np.ndarray:
        q = np.asarray(state["joint_q"], dtype=np.float32)
        dq = np.asarray(state["joint_dq"], dtype=np.float32)
        obs = np.empty(NUM_OBS, dtype=np.float32)
        obs[0:29] = self.last_action                                   # actions (scale 1.0)
        obs[29:32] = np.asarray(state["base_ang_vel"], dtype=np.float32) * ANG_VEL_SCALE
        obs[32] = np.float32(cmd[2])                                   # command_ang_vel (scale 1.0)
        obs[33:35] = np.asarray(cmd, dtype=np.float32)[:2]              # command_lin_vel (scale 1.0)
        obs[35] = np.cos(self.phase[0]); obs[36] = np.cos(self.phase[1])  # cos_phase
        obs[37:66] = q - self.default_angles                           # dof_pos - default (scale 1.0)
        obs[66:95] = dq * DOF_VEL_SCALE                                # dof_vel (scale 0.05)
        obs[95:98] = quat_rotate_inverse(np.asarray(state["base_quat"], dtype=np.float32),
                                         np.array([0.0, 0.0, -1.0], dtype=np.float32))
        obs[98] = np.sin(self.phase[0]); obs[99] = np.sin(self.phase[1])  # sin_phase
        return obs

    def reset(self, state: dict, cmd=(0.0, 0.0, 0.0), base_height=None) -> None:
        # base_height ignoré : AUCUN terme de hauteur dans l'obs loco (yaml:88)
        self.last_action[:] = 0.0
        self.phase[:] = (0.0, np.pi)   # policy.cpp:178-179 (reset/init_phase_components)
        self.is_standing = False

    def step(self, state: dict, cmd, base_height=None) -> np.ndarray:
        """Un tick policy 50 Hz. Retourne target_dof_pos (29) = default + 0.25*clip(action,±100)."""
        cmd = np.asarray(cmd, dtype=np.float64)[:3]
        self._update_phase(cmd)
        obs = self._obs(state, cmd).reshape(1, NUM_OBS)
        raw = self.sess.run([self.out_name], {self.in_name: obs})[0].reshape(-1)
        action = np.clip(raw, -ACTION_CLIP, ACTION_CLIP).astype(np.float32)  # policy.cpp:224
        self.last_action = action.copy()
        return self.default_angles + action * ACTION_SCALE                   # policy.cpp:332

    # ----------------------------------------------------------- spawn MuJoCo seul
    def spawn_mujoco(self, m, d) -> None:
        """Spawn au sol (même scan que homie_lane.spawn / policy_motion) avec la default
        pose FastSAC ; adressage PAR NOM des 29 joints du contrat (scène 43dof OK)."""
        import mujoco

        if m.njnt == 1 + 29:
            qadr = np.arange(7, 7 + 29, dtype=int)
        else:
            jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in BODY_JOINT_NAMES]
            if any(j < 0 for j in jids):
                raise ValueError(f"joints du contrat absents du modèle : {BODY_JOINT_NAMES}")
            qadr = np.array([m.jnt_qposadr[j] for j in jids], dtype=int)
        d.qpos[0:7] = (0.0, 0.0, 0.82, 1.0, 0.0, 0.0, 0.0)
        d.qpos[7:] = 0.0
        d.qpos[qadr] = self.default_angles
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(m, d)
        for dz in np.arange(0.0, -0.30, -0.0005):
            d.qpos[2] = 0.82 + dz
            mujoco.mj_forward(m, d)
            if d.ncon > 0:
                d.qpos[2] = 0.82 + dz + 0.001
                break
        mujoco.mj_forward(m, d)
        self.reset(None)
