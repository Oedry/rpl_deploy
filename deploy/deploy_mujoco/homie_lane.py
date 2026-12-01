# homie_lane.py — lane InternRobotics/OpenHomie (deploy.onnx) pour run_sim.py — 100 % ADDITIF :
# aucune lane existante (motion / isaac / mjlab_stair / rpl) n'est modifiée ; ce fichier n'est
# importé que si la config a format: "homie" (ou PAD_MANIP_FORMAT=homie en mode manipulation).
#
# Contrat répliqué depuis ~/unitree/OpenHomie (MujocoDeploy/mujoco_deploy_g1.py + g1.yaml et
# HomieRL/legged_gym compute_observations, vérifié en simulation headless) :
#   - ONNX HomieDeploy/deploy.onnx : entrée "input" [batch,456] = 6 frames d'historique x 76 obs,
#     sortie "output" [batch,12] = actions JAMBES seules (les 15 DDL waist+bras sont tenus par
#     PD fixe kp=100/kd=0.5 côté harness via les kps/kds de la config).
#   - obs/frame (76) : cmd(3)*[2.0,2.0,0.25] | height_cmd(1, absolu, ex. 0.74) |
#     base_ang_vel corps(3)*0.25 | projected_gravity(3) | dof_pos-default(27) | dof_vel(27)*0.05 |
#     last_action(12). Historique : frame la plus vieille en premier, la neuve en dernier
#     (obs_buf = cat(obs_buf[:,76:], obs neuve) côté entraînement).
#   - 27 DDL dans l'ordre XML de HomieRL g1.xml : 12 jambes + waist_yaw + 14 bras
#     (PAS de waist_roll/pitch) — remappés PAR NOM depuis les 29 BODY_JOINT_NAMES du harness.
#   - action : q_target_jambes = default_legs + 0.25 * action (action_scale), clip ±100.
#   - spawn au sol : pose par défaut, bassin abaissé jusqu'au contact des semelles (+1 mm),
#     historique amorcé avec l'obs courante (pas de chute libre ni d'élastique au démarrage).
#   - OMP_NUM_THREADS=1 / ORT threads=1 forcés (évite la saturation CPU, boucle 50 Hz fluide).
import os

# Forcé (pas setdefault) : la lane Homie tourne à 1 thread partout dès l'import.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["ORT_NUM_THREADS"] = "1"

from collections import deque

import mujoco
import numpy as np

# Contrat harness 29 DDL (réutilisé tel quel depuis rpl_lane — aucun changement côté RPL)
from rpl_lane import BODY_JOINT_NAMES, STAND, quat_rotate_inverse

# --- contrat OpenHomie (HomieDeploy/g1.yaml + HomieRL g1_29dof_config.py) ---
# 27 DDL, ordre XML HomieRL g1_description/g1.xml = 29 BODY_JOINT_NAMES SANS waist_roll/pitch
HOMIE27_IDX29 = list(range(13)) + list(range(15, 29))  # indices des 27 DDL Homie dans les 29
HOMIE27_NAMES = [BODY_JOINT_NAMES[i] for i in HOMIE27_IDX29]
HOMIE_STAND27 = np.array((-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2 + (0.0,) * 15, dtype=np.float32)
# gains jambes Homie (kps/kds des 12 actionneurs jambes de g1.yaml) ; waist+bras = PD fixe 100/0.5
HOMIE_KP12 = np.array((100, 100, 100, 150, 40, 40) * 2, dtype=np.float32)
HOMIE_KD12 = np.array((2.0, 2.0, 2.0, 4.0, 2.0, 2.0) * 2, dtype=np.float32)
UPPER_KP, UPPER_KD = 100.0, 0.5
# gains 29 DDL pour le harness (run_sim applique ces kps/kds à tout le corps)
HOMIE_KP29 = np.concatenate([HOMIE_KP12, np.full(17, UPPER_KP, dtype=np.float32)]).astype(np.float32)
HOMIE_KD29 = np.concatenate([HOMIE_KD12, np.full(17, UPPER_KD, dtype=np.float32)]).astype(np.float32)
CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)
ANG_VEL_SCALE = 0.25
DOF_POS_SCALE = 1.0
DOF_VEL_SCALE = 0.05
ACTION_SCALE = 0.25
HIST_LEN = 6
OBS1_DIM = 76          # 3+1+3+3+27+27+12
NUM_OBS = HIST_LEN * OBS1_DIM  # 456
NUM_ACTIONS = 12       # jambes seules
DEFAULT_HEIGHT = 0.74  # height_cmd nominal (base_height_target de l'entraînement) — PAS 0.34


class HomieLane:
    """Boucle policy OpenHomie deploy.onnx (loco jambes 12 DDL) dans le harness run_sim.

    Interface compatible RplLane : spawn(), step(d, cmd, base_height, stand), last_action,
    default_angles, use_teacher/teacher_kp (no-op, pour les appels génériques du harness).
    """

    def __init__(self, policy_path, config, m, d):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(policy_path, sess_options=so, providers=["CPUExecutionProvider"])
        names = {i.name for i in self.sess.get_inputs()}
        assert "input" in names, f"[HOMIE] contrat ONNX inattendu: {names}"
        self.in_name = "input"
        self.out_name = self.sess.get_outputs()[0].name
        ishape = self.sess.get_inputs()[0].shape
        oshape = self.sess.get_outputs()[0].shape
        assert ishape[-1] == NUM_OBS and oshape[-1] == NUM_ACTIONS, (ishape, oshape)

        self.m = m
        self.default_angles = STAND.copy()          # 29 DDL (contrat harness)
        self.default27 = HOMIE_STAND27.copy()       # 27 DDL (contrat obs Homie)
        self.action_scale = float(config.get("action_scale", ACTION_SCALE))
        self.cmd_scale = np.array(config.get("cmd_scale", CMD_SCALE), dtype=np.float32)
        self.default_height = float(config.get("default_cmd_height", DEFAULT_HEIGHT))
        self.min_height = float(config.get("min_cmd_height", 0.30))
        self.max_height = float(config.get("max_cmd_height", DEFAULT_HEIGHT))

        # adressage PAR NOM : 29 (harness) et 27 (obs Homie, ordre XML Homie)
        jids29 = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in BODY_JOINT_NAMES]
        missing = [n for n, j in zip(BODY_JOINT_NAMES, jids29) if j < 0]
        if missing:
            raise ValueError(f"[HOMIE] joints du contrat absents du modèle : {missing}")
        self.qposadr29 = np.array([m.jnt_qposadr[j] for j in jids29], dtype=int)
        self.dofadr29 = np.array([m.jnt_dofadr[j] for j in jids29], dtype=int)
        self.qposadr27 = self.qposadr29[HOMIE27_IDX29]
        self.dofadr27 = self.dofadr29[HOMIE27_IDX29]

        self.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.obs_hist = deque(maxlen=HIST_LEN)
        for _ in range(HIST_LEN):
            self.obs_hist.append(np.zeros(OBS1_DIM, dtype=np.float32))
        # compatibilité appels génériques du harness (run_sim / test headless)
        self.use_teacher = False
        self.teacher_kp = None
        self.teacher_kd = None
        self.mask_arms_obs = False
        self.mask_mode = "off"

    def set_teacher(self, on: bool) -> None:
        """No-op : la lane Homie n'a pas de teacher (contrat propre)."""
        self.use_teacher = False

    def _obs1(self, d, cmd, height):
        quat = d.qpos[3:7]
        omega = d.qvel[3:6] * ANG_VEL_SCALE
        grav = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        qj = (d.qpos[self.qposadr27] - self.default27) * DOF_POS_SCALE
        dqj = d.qvel[self.dofadr27] * DOF_VEL_SCALE
        frame = np.concatenate([
            np.asarray(cmd, dtype=np.float32)[:3] * self.cmd_scale,  # cmd (3)
            np.array([height], dtype=np.float32),                    # height_cmd (1)
            omega.astype(np.float32),                                # base_ang_vel (3)
            grav,                                                    # projected_gravity (3)
            qj.astype(np.float32),                                   # dof_pos - default (27)
            dqj.astype(np.float32),                                  # dof_vel (27)
            self.last_action,                                        # last_action (12)
        ]).astype(np.float32)
        assert frame.shape[0] == OBS1_DIM, frame.shape
        return frame

    def reset_history(self, d, cmd=(0.0, 0.0, 0.0), base_height=None):
        """Réamorce l'historique avec l'obs courante x6 — à appeler à l'activation de la lane
        (switch RPL<->Homie) pour éviter une entrée d'historique périmée."""
        h = self.default_height if base_height is None else float(base_height)
        frame = self._obs1(d, cmd, h)
        self.obs_hist.clear()
        for _ in range(HIST_LEN):
            self.obs_hist.append(frame.copy())
        self.last_action[:] = 0.0

    def spawn(self, d, spawn_z=None, spawn_xy=(0.0, 0.0)):
        """Spawn au sol propre : pose par défaut, bassin abaissé jusqu'au contact des semelles
        (+1 mm) si spawn_z=None — pas de chute libre ni d'élastique au démarrage."""
        z0 = float(spawn_z) if spawn_z is not None else 0.82
        d.qpos[0:7] = (float(spawn_xy[0]), float(spawn_xy[1]), z0, 1.0, 0.0, 0.0, 0.0)
        d.qpos[7:] = 0.0
        d.qpos[self.qposadr29] = self.default_angles
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        if spawn_z is None:
            mujoco.mj_forward(self.m, d)
            for dz in np.arange(0.0, -0.30, -0.0005):
                d.qpos[2] = z0 + dz
                mujoco.mj_forward(self.m, d)
                if d.ncon > 0:
                    d.qpos[2] = z0 + dz + 0.001
                    break
        mujoco.mj_forward(self.m, d)
        self.reset_history(d, np.zeros(3, dtype=np.float32), self.default_height)

    def step(self, d, cmd, base_height=None, stand=None):
        """Un tick policy (50 Hz). cmd = (vx, vy, wz) ; stand ignoré (pas de terme stand
        dans l'obs Homie — en mode manip le harness met cmd=0). Retourne target_dof_pos (29)."""
        h = self.default_height if base_height is None else float(base_height)
        h = float(np.clip(h, self.min_height, self.max_height))
        self.obs_hist.append(self._obs1(d, cmd, h))
        obs = np.zeros((1, NUM_OBS), dtype=np.float32)
        for i, frame in enumerate(self.obs_hist):  # vieille -> neuve
            obs[0, i * OBS1_DIM:(i + 1) * OBS1_DIM] = frame
        action = self.sess.run([self.out_name], {self.in_name: obs})[0].reshape(-1)
        action = np.clip(action, -100.0, 100.0).astype(np.float32)
        self.last_action = action.copy()
        target = np.zeros(29, dtype=np.float32)
        target[HOMIE27_IDX29[0]:HOMIE27_IDX29[0] + NUM_ACTIONS] = action * self.action_scale + self.default27[:NUM_ACTIONS]
        # waist_yaw + 14 bras restent à 0 (pose par défaut Homie) — en mode manip l'arbiter
        # écrase les épaules/coudes (ARM_MANIP_POSE) par-dessus cette cible.
        return target
