# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/policy_homie.py).
# Pont entre le runtime backend-agnostique (runtime.py, SANS mujoco) et la lane homie
# du repo (deploy/deploy_mujoco/homie_lane.py, importée EN LECTURE SEULE, jamais modifiée).
#
# Principe : la lane HomieLane est instanciée SANS son __init__ (qui exige un modèle
# mujoco) et réanime avec des attributs fixés sur le layout "lowstate-like" de
# backend.py : qpos = [x,y,z, quat(4), joint_q(29)], qvel = [v(3), w(3), joint_dq(29)].
# Ainsi _obs1() / step() / reset_history() de la lane sont réutilisés À L'IDENTIQUE
# (même code, même poids ONNX) — tout écart vs M1 est un signal d'alarme, pas une correction.
# Seul spawn_mujoco() touche à mujoco, et uniquement via la lane elle-même (appelée par
# l'adapter MuJoCo, jamais par runtime.py).
import os
import sys
from collections import deque
from types import SimpleNamespace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEPLOY_MUJOCO = os.path.abspath(os.path.join(_HERE, "..", "deploy_mujoco"))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_DEPLOY_MUJOCO, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Lane homie du repo (LECTURE SEULE) + contrat 29 DDL
from homie_lane import (  # noqa: E402
    HIST_LEN,
    HOMIE27_IDX29,
    NUM_ACTIONS,
    NUM_OBS,
    OBS1_DIM,
    HomieLane,
)
from rpl_lane import STAND  # noqa: E402  (pose par défaut 29 DDL, contrat harness)

# Layout lowstate-like : 29 joints en qpos[7:36] / qvel[6:35] (ordre mapping.md)
_QPOSADR29 = np.arange(7, 7 + 29, dtype=int)
_DOFADR29 = np.arange(6, 6 + 29, dtype=int)


class HomiePolicy:
    """Policy OpenHomie deploy.onnx (obs 456 -> 12 actions jambes) pilotée par dicts.

    L'instance HomieLane sous-jacente (.lane) réutilise le code obs de la lane homie
    sans modification ; les entrées/sorties passent par des tableaux numpy construits
    depuis le dict lowstate-like du backend.
    """

    def __init__(self, policy_path: str, config: dict):
        import onnxruntime as ort

        lane = HomieLane.__new__(HomieLane)  # __init__ mujoco non appelé (pas de modèle ici)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        lane.sess = ort.InferenceSession(policy_path, sess_options=so, providers=["CPUExecutionProvider"])
        names = {i.name for i in lane.sess.get_inputs()}
        assert "input" in names, f"[HOMIE] contrat ONNX inattendu: {names}"
        lane.in_name = "input"
        lane.out_name = lane.sess.get_outputs()[0].name
        ishape = lane.sess.get_inputs()[0].shape
        oshape = lane.sess.get_outputs()[0].shape
        assert ishape[-1] == NUM_OBS and oshape[-1] == NUM_ACTIONS, (ishape, oshape)

        lane.default_angles = STAND.copy()                       # 29 DDL (contrat harness)
        from homie_lane import HOMIE_STAND27
        lane.default27 = HOMIE_STAND27.copy()                    # 27 DDL (contrat obs Homie)
        lane.action_scale = float(config.get("action_scale", 0.25))       # homie_lane_43dof.yaml
        lane.cmd_scale = np.array(config.get("cmd_scale", [2.0, 2.0, 0.25]), dtype=np.float32)
        lane.default_height = float(config.get("default_cmd_height", 0.74))
        lane.min_height = float(config.get("min_cmd_height", 0.60))
        lane.max_height = float(config.get("max_cmd_height", 0.74))
        lane.qposadr29 = _QPOSADR29.copy()
        lane.dofadr29 = _DOFADR29.copy()
        lane.qposadr27 = _QPOSADR29[HOMIE27_IDX29]
        lane.dofadr27 = _DOFADR29[HOMIE27_IDX29]
        lane.last_action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        lane.obs_hist = deque(maxlen=HIST_LEN)
        for _ in range(HIST_LEN):
            lane.obs_hist.append(np.zeros(OBS1_DIM, dtype=np.float32))
        lane.use_teacher = False
        lane.teacher_kp = None
        lane.teacher_kd = None
        lane.mask_arms_obs = False
        lane.mask_mode = "off"
        self.lane = lane
        self._qpos = np.zeros(36, dtype=np.float64)   # layout lowstate-like
        self._qvel = np.zeros(35, dtype=np.float64)
        self._fake_d = SimpleNamespace(qpos=self._qpos, qvel=self._qvel)

    # ------------------------------------------------------------------ API dict
    def _load_state(self, state: dict) -> None:
        self._qpos[0:3] = state["base_pos"]
        self._qpos[3:7] = state["base_quat"]          # w,x,y,z (même convention MuJoCo)
        self._qpos[7:36] = state["joint_q"]
        self._qvel[0:3] = state["base_lin_vel"]
        self._qvel[3:6] = state["base_ang_vel"]       # gyro trame corps = qvel[3:6] free joint
        self._qvel[6:35] = state["joint_dq"]

    def reset(self, state: dict, cmd=(0.0, 0.0, 0.0), base_height=None) -> None:
        """Réamorce l'historique 6x76 avec l'obs courante (== homie_lane.reset_history)."""
        self._load_state(state)
        self.lane.reset_history(self._fake_d, np.asarray(cmd, dtype=np.float32), base_height)

    def step(self, state: dict, cmd, base_height=None) -> np.ndarray:
        """Un tick policy 50 Hz. Retourne target_dof_pos (29) — code lane.step() inchangé."""
        self._load_state(state)
        return self.lane.step(self._fake_d, cmd, base_height=base_height)

    # ----------------------------------------------------------- spawn MuJoCo seul
    def spawn_mujoco(self, m, d) -> None:
        """Spawn au sol identique à la lane homie (réservé à l'adapter MuJoCo : seul
        appel indirect à mujoco, via la lane du repo). Pour un modèle 43dof (mains
        intercalées dans l'ordre XML), les adresses de la lane sont temporairement
        recalculées PAR NOM (même règle que rpl_lane) le temps du spawn, puis
        restaurées sur le layout lowstate-like (contrat 29) utilisé par step()."""
        import mujoco
        from rpl_lane import BODY_JOINT_NAMES
        self.lane.m = m  # HomieLane.spawn utilise self.m
        if m.njnt != 1 + 29:
            jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in BODY_JOINT_NAMES]
            if any(j < 0 for j in jids):
                raise ValueError(f"joints du contrat absents du modèle : {BODY_JOINT_NAMES}")
            q29 = np.array([m.jnt_qposadr[j] for j in jids], dtype=int)
            v29 = np.array([m.jnt_dofadr[j] for j in jids], dtype=int)
            saved = (self.lane.qposadr29.copy(), self.lane.dofadr29.copy(),
                     self.lane.qposadr27.copy(), self.lane.dofadr27.copy())
            self.lane.qposadr29, self.lane.dofadr29 = q29, v29
            self.lane.qposadr27, self.lane.dofadr27 = q29[HOMIE27_IDX29], v29[HOMIE27_IDX29]
            try:
                HomieLane.spawn(self.lane, d)
            finally:
                (self.lane.qposadr29, self.lane.dofadr29,
                 self.lane.qposadr27, self.lane.dofadr27) = saved
        else:
            HomieLane.spawn(self.lane, d)
