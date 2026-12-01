# rpl_lane.py — lane RPL (amazon-far/RPL) pour deploy_mujoco_pad.py — 100 % ADDITIF :
# aucune lane existante (motion / isaac / mjlab_stair) n'est modifiée ; ce fichier n'est
# importé que si la config a format: "rpl".
#
# Contrat répliqué depuis rpl_sim2sim (RPL repo, non modifié) :
#   - modèle ONNX rpl_holosoma_model_19999.onnx, entrées actor_obs_lower_body [1,5761] et
#     actor_obs_upper_body [1,575], sortie actions [1,29] (policy.py::prepare_obs_for_rl)
#   - actor_obs (115 terms, ordre obs_dict de inference_presets.py) × historique 5 -> 575
#   - perception_obs = cam_depth 2×1×27×48 = 2592, historique 2, push tous les 5 ticks -> 5184
#   - command_lin_vel_obs = 2, historique 1 -> 2 ; lower = 575+5184+2 = 5761
#   - depth : 2 caméras (cam_front_depth, cam_back_depth) 240x135 -> resize 48x27 bicubic,
#     clip [0.1, 2.0], normalisé (x-0.1)/1.9 - 0.5, delay 1 frame (image_server.py)
#   - spawn au sol (qpos[2] au contact des semelles), policy active dès t=0, vy forcé à 0
#   - action : q_target = default_angles + 0.25 * action (policy_action_scale), clip ±100,
#     kp/kd RPL (_KP/_KD de inference_presets.py), ordre des joints = ordre XML (identique
#     à dof_names holosoma, vérifié)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from collections import deque

import cv2
import mujoco
import numpy as np

# _STAND / _KP / _KD de rpl_sim2sim/inference_presets.py (G1 29 dof, ordre XML)
STAND = np.array((-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2 + (0.0,) * 17, dtype=np.float32)
RPL_KP = np.array((100, 100, 100, 150, 40, 40) * 2 + (200, 40, 40) + (40,) * 14, dtype=np.float32)
RPL_KD = np.array((2.0, 2.0, 2.0, 4.0, 2.0, 2.0) * 2 + (5.0, 5.0, 5.0) + (1.0,) * 14, dtype=np.float32)
UPPER_IDX = list(range(15, 29))  # dof_names_upper_body (14)
# 29 joints "body" du contrat RPL, ordre XML du g1_29dof freebase (identique à
# l'ordre dof_names holosoma). Sert au remapping PAR NOM quand le modèle a plus
# de 29 joints (ex. G1 43 dof avec mains : les joints des mains sont intercalés
# dans l'ordre XML, les slices qpos[7:36] ne tombent alors pas sur les bons joints).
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
NEAR_CLIP, FAR_CLIP = 0.1, 2.0
DEPTH_W, DEPTH_H = 48, 27
CAM_NAMES = ("cam_front_depth", "cam_back_depth")
# Échelle de command_base_height dans l'obs (h_m * 2.0), inchangée.
BASE_HEIGHT_SCALE = 2.0
# Verrou crouch != walk : hystérésis de hauteur sous la cible nominale et seuil
# de retour du waist_yaw (rad) — inactif en production (h = 0.75, waist_yaw = 0).
LOCK_HYST = 0.05
LOCK_WAIST_YAW = 0.10


def quat_rotate_inverse(q, v):
    # identique à deploy_mujoco_pad.py::quat_rotate_inverse (R(q)^T v, q = w,x,y,z MuJoCo)
    w = q[0]
    qv = q[1:4]
    t = 2.0 * np.cross(qv, v)
    return (v - w * t + np.cross(qv, t)).astype(np.float32)


class RplLane:
    """Boucle policy RPL depth student dans le harness deploy_mujoco_pad (lane 'rpl')."""

    def __init__(self, policy_path, config, m, d):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(policy_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.in_lower = "actor_obs_lower_body"
        self.in_upper = "actor_obs_upper_body"
        self.out_name = self.sess.get_outputs()[0].name
        names = {i.name for i in self.sess.get_inputs()}
        assert {self.in_lower, self.in_upper} <= names, f"contrat ONNX inattendu: {names}"

        self.m = m
        self.default_angles = STAND.copy()
        self.action_scale = float(config.get("action_scale", 0.25))
        # Commandes hauteur / taille / stand (extensions optionnelles de step) —
        # repli sûr si absentes du yaml = comportement production historique.
        self.default_cmd_height = float(config.get("default_cmd_height", 0.75))
        self.min_cmd_height = float(config.get("min_cmd_height", 0.40))
        self.max_cmd_height = float(config.get("max_cmd_height", 0.80))
        self.max_waist_yaw = float(config.get("max_waist_yaw", 0.50))
        self.lock_height = self.default_cmd_height - LOCK_HYST
        self.lock_waist_yaw = LOCK_WAIST_YAW
        self.cam_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in CAM_NAMES]
        if any(c < 0 for c in self.cam_ids):
            raise ValueError(f"[RPL] caméras depth {CAM_NAMES} absentes du modèle — utiliser la scène RPL")
        # Indices qpos/dof des 29 joints du contrat. Modèle 29 dof (freebase en tête) :
        # slices [7:36] / [6:35]. Modèle > 29 joints (ex. 43 dof avec mains) : remapping
        # PAR NOM des BODY_JOINT_NAMES (ordre contrat, pas ordre XML du modèle).
        if m.njnt == 1 + len(BODY_JOINT_NAMES):
            self.qposadr = np.arange(7, 7 + len(BODY_JOINT_NAMES), dtype=int)
            self.dofadr = np.arange(6, 6 + len(BODY_JOINT_NAMES), dtype=int)
        else:
            jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in BODY_JOINT_NAMES]
            missing = [n for n, j in zip(BODY_JOINT_NAMES, jids) if j < 0]
            if missing:
                raise ValueError(f"[RPL] joints du contrat absents du modèle : {missing}")
            self.qposadr = np.array([m.jnt_qposadr[j] for j in jids], dtype=int)
            self.dofadr = np.array([m.jnt_dofadr[j] for j in jids], dtype=int)
        self.renderer = mujoco.Renderer(m, height=135, width=240)
        self.renderer.enable_depth_rendering()

        self.actor_hist = deque(maxlen=5)
        self.perc_hist = deque(maxlen=2)
        self.cmd_hist = deque(maxlen=1)
        self.depth_delay = deque(maxlen=2)
        self.last_action = np.zeros((1, 29), dtype=np.float32)
        self.stand_command = 0.0  # 0 = stance (debout), 1 = walk
        self.tick = 0
        # Mode manipulation : masque les 14 DDL des bras (UPPER_IDX) dans l'obs envoyée
        # à la policy (dof_pos et last_action mis à 0, comme si bras en pose nominale).
        # La policy ne réagit alors plus aux mouvements de bras -> le bassin reste droit.
        # Les vrais bras continuent de bouger (commande séparée via l'arbiter).
        self.mask_arms_obs = False

    def spawn(self, d, spawn_z, spawn_xy=(0.0, 0.0)):
        """Spawn au sol, pieds au contact, pose stand RPL, policy active dès t=0.
        Le robot doit être le 1er body du modèle : freebase en qpos[0:7], joints en qpos[7:36]
        (slices bornés -> compatible scènes multi-objets, ex. scène métro avec PAD_SCENE)."""
        d.qpos[0:7] = (float(spawn_xy[0]), float(spawn_xy[1]), float(spawn_z), 1.0, 0.0, 0.0, 0.0)
        d.qpos[7:] = self.m.qpos0[7:]  # préserve la position initiale des objets mobiles de la scène (qpos[50:])
        d.qpos[self.qposadr] = self.default_angles
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(self.m, d)

    def render_depth(self, d):
        """2 caméras depth -> [2,1,27,48] float32 normalisé [-0.5,0.5], delay 1 frame."""
        frames = []
        for cid in self.cam_ids:
            self.renderer.update_scene(d, camera=cid)
            dep = self.renderer.render()  # mètres (mujoco >= 3.x, depth rendering linéaire)
            f = cv2.resize(dep, (DEPTH_W, DEPTH_H), interpolation=cv2.INTER_CUBIC)
            f = np.clip(f, NEAR_CLIP, FAR_CLIP)
            f = (f - NEAR_CLIP) / (FAR_CLIP - NEAR_CLIP) - 0.5
            frames.append(f[None].astype(np.float32))
        img = np.stack(frames, axis=0)  # [2,1,27,48]
        self.depth_delay.append(img.copy())
        served = self.depth_delay[0] if len(self.depth_delay) < 2 else self.depth_delay[-2]
        return served

    def _hist(self, h, maxlen, dim):
        """Historique [1, maxlen*dim], frames les plus récentes à droite, zéros à gauche
        (identique à policy.py::_update_obs_history : 'zero frames before the first push')."""
        out = np.zeros((1, maxlen * dim), dtype=np.float32)
        frames = list(h)
        if frames:
            cur = np.concatenate(frames, axis=1)
            out[0, maxlen * dim - cur.shape[1]:] = cur[0]
        return out

    def step(self, d, cmd, base_height=None, waist_dofs=None, stand=None):
        """Un tick policy (50 Hz). cmd = (vx, vy, wz) ; vy forcé à 0. Retourne target_dof_pos (29).

        Extensions optionnelles — avec les défauts, le comportement est STRICTEMENT
        identique à la production (aucun appelant existant n'est affecté) :
          base_height : cible de command_base_height en m (défaut default_cmd_height,
                        clampée dans [min_cmd_height, max_cmd_height]) ; l'obs reçoit h*2.0.
          waist_dofs  : cibles command_waist_dofs (3) = [yaw, roll, pitch] en rad
                        (défaut zeros(3) ; yaw clampé à ±max_waist_yaw).
          stand       : flag command_stand forcé (0 = stance, 1 = walk) ;
                        None = auto-walk one-way historique (0 -> 1 sur cmd non nulle).
        Verrou strict crouch != walk : si h < default_cmd_height - LOCK_HYST ou
        |waist_yaw| > LOCK_WAIST_YAW, alors stand est forcé à 0 et vx/wz sont annulés
        (aucune commande de marche tant que la hauteur n'est pas revenue à >= 0.70 m
        et le waist_yaw proche de 0). Inactif en production (h = 0.75, waist_yaw = 0).
        """
        vx, wz = float(cmd[0]), float(cmd[2])
        h = self.default_cmd_height if base_height is None else float(base_height)
        h = float(np.clip(h, self.min_cmd_height, self.max_cmd_height))
        if waist_dofs is None:
            w = np.zeros(3, dtype=np.float32)
        else:
            w = np.asarray(waist_dofs, dtype=np.float32).reshape(3).copy()
            w[0] = np.clip(w[0], -self.max_waist_yaw, self.max_waist_yaw)
        if stand is None:
            # auto-walk : commande non nulle -> mode walk (stand_command = 1), comme RPL
            if (abs(vx) > 1e-3 or abs(wz) > 1e-3) and self.stand_command == 0.0:
                self.stand_command = 1.0
            s = self.stand_command
        else:
            s = float(stand)
            self.stand_command = s
        # verrou crouch != walk (stance forcée + vitesses nulles)
        if h < self.lock_height or abs(float(w[0])) > self.lock_waist_yaw:
            s = 0.0
            self.stand_command = 0.0
            vx = 0.0
            wz = 0.0
        lin = np.array([[vx * s, 0.0]], dtype=np.float32)  # vy = 0 (pas de latéral)
        ang = np.array([[wz * s]], dtype=np.float32)

        quat = d.qpos[3:7]
        last_act = self.last_action[0].copy()
        dof_pos_obs = (d.qpos[self.qposadr] - self.default_angles).astype(np.float32)
        if self.mask_arms_obs:
            # masque les bras dans l'obs : la policy les croit en pose nominale
            last_act[UPPER_IDX] = 0.0
            dof_pos_obs[UPPER_IDX] = 0.0
        frame = np.concatenate(
            [
                last_act,                                              # actions (29)
                (d.qvel[3:6] * 0.25).astype(np.float32),               # base_ang_vel (3) scale 0.25
                ang[0],                                                # command_ang_vel (1)
                np.array([h * BASE_HEIGHT_SCALE], dtype=np.float32),   # command_base_height (1) scale 2.0
                lin[0],                                                # command_lin_vel (2)
                np.array([s], dtype=np.float32),                       # command_stand (1)
                w,                                                     # command_waist_dofs (3)
                dof_pos_obs,                                           # dof_pos (29, par nom)
                (d.qvel[self.dofadr] * 0.05).astype(np.float32),                  # dof_vel (29) scale 0.05
                quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0])), # projected_gravity (3)
                self.default_angles[UPPER_IDX],                        # ref_upper_dof_pos (14)
            ]
        ).astype(np.float32).reshape(1, -1)
        assert frame.shape[1] == 115, frame.shape

        self.actor_hist.append(frame)
        self.cmd_hist.append(lin)
        self.tick += 1
        if self.tick % 5 == 0:  # perception push tous les 5 ticks (10 Hz)
            self.perc_hist.append(self.render_depth(d).reshape(1, -1))

        actor = self._hist(self.actor_hist, 5, 115)     # [1, 575]
        perc = self._hist(self.perc_hist, 2, 2592)      # [1, 5184]
        cmdo = self._hist(self.cmd_hist, 1, 2)          # [1, 2]
        lower = np.concatenate([actor, perc, cmdo], axis=1).astype(np.float32)  # [1, 5761]
        assert lower.shape[1] == 5761, lower.shape

        out = self.sess.run([self.out_name], {self.in_lower: lower, self.in_upper: actor})[0]
        action = np.clip(out, -100.0, 100.0).astype(np.float32).reshape(1, 29)
        self.last_action = action.copy()
        scaled = action * self.action_scale
        return self.default_angles + scaled[0]
