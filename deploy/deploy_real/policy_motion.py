# CHANGEMENTS (M1.7-P5) : fichier 100 % nouveau (deploy/deploy_real/policy_motion.py).
# Lane motion (deploy/pre_train/g1/motion.pt, TorchScript) derrière la MÊME interface que
# policy_homie.HomiePolicy (reset/step/lane/spawn_mujoco) -> branchable dans runtime.py
# sans toucher au runtime. Contrat copié de deploy/deploy_real/deploy_real.py (lecture
# seule, voir MOTION_NOTES.md) : obs 47, 12 actions jambes, hauts tenus, gains g1.yaml.
import os
import sys
from types import SimpleNamespace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEPLOY_MUJOCO = os.path.abspath(os.path.join(_HERE, "..", "deploy_mujoco"))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_DEPLOY_MUJOCO, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from rpl_lane import STAND  # noqa: E402  (pose 29 DDL = default_angles jambes + 17 zéros)

# Contrat motion — sources : deploy/deploy_real/configs/g1.yaml + deploy_real.py (MOTION_NOTES.md)
NUM_ACTIONS = 12          # g1.yaml:39 — actions = 12 jambes seules
NUM_OBS = 47              # g1.yaml:40
ANG_VEL_SCALE = 0.25      # g1.yaml:33
DOF_POS_SCALE = 1.0       # g1.yaml:34
DOF_VEL_SCALE = 0.05      # g1.yaml:35
ACTION_SCALE = 0.25       # g1.yaml:37
CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)   # g1.yaml:38
MAX_CMD = np.array([0.8, 0.5, 1.57], dtype=np.float32)      # g1.yaml:42
LEG_KPS = np.array([100, 100, 100, 150, 40, 40] * 2, dtype=np.float32)   # g1.yaml:13
LEG_KDS = np.array([2, 2, 2, 4, 2, 2] * 2, dtype=np.float32)             # g1.yaml:14
ARM_WAIST_KPS = np.array([300, 300, 300, 100, 100, 50, 50, 20, 20, 20,
                          100, 100, 50, 50, 20, 20, 20], dtype=np.float32)  # g1.yaml:22-25
ARM_WAIST_KDS = np.array([3, 3, 3, 2, 2, 2, 2, 1, 1, 1,
                          2, 2, 2, 2, 1, 1, 1], dtype=np.float32)           # g1.yaml:26-29
KPS29 = np.concatenate([LEG_KPS, ARM_WAIST_KPS]).astype(np.float32)     # writer 29 DDL
KDS29 = np.concatenate([LEG_KDS, ARM_WAIST_KDS]).astype(np.float32)
DEFAULT29 = STAND.copy()          # g1.yaml default_angles(12) + arm_waist_target(17 zéros)
PHASE_PERIOD = 0.8                # deploy_real.py:190
CONTROL_DT = 0.02                 # g1.yaml:2 (50 Hz)


def get_gravity_orientation(q):
    # identique à deploy/deploy_real/common/rotation_helper.py:5-16 (contrat motion)
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([2.0 * (-qz * qx + qw * qy),
                     -2.0 * (qz * qy + qw * qx),
                     1.0 - 2.0 * (qw * qw + qz * qz)], dtype=np.float32)


class MotionPolicy:
    """Lane motion derrière l'interface HomiePolicy (reset/step/lane/spawn_mujoco)."""

    def __init__(self, policy_path: str, config: dict | None = None):
        self.policy = torch.jit.load(policy_path, map_location="cpu")
        self.policy.eval()
        self.default_angles = DEFAULT29.copy()
        self.lane = SimpleNamespace(default_angles=self.default_angles)  # interface runtime
        self.action = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.counter = 0
        self.obs = np.zeros(NUM_OBS, dtype=np.float32)

    def reset(self, state: dict, cmd=(0.0, 0.0, 0.0), base_height=None) -> None:
        self.counter = 0
        self.action[:] = 0.0

    def step(self, state: dict, cmd, base_height=None) -> np.ndarray:
        """Un tick policy 50 Hz. Retourne target_dof_pos (29) — contrat deploy_real.py."""
        qj = (np.asarray(state["joint_q"], dtype=np.float32)[:NUM_ACTIONS]
              - self.default_angles[:NUM_ACTIONS]) * DOF_POS_SCALE
        dqj = np.asarray(state["joint_dq"], dtype=np.float32)[:NUM_ACTIONS] * DOF_VEL_SCALE
        ang_vel = np.asarray(state["base_ang_vel"], dtype=np.float32) * ANG_VEL_SCALE
        grav = get_gravity_orientation(state["base_quat"])
        phase = (self.counter * CONTROL_DT) % PHASE_PERIOD / PHASE_PERIOD
        self.obs[:3] = ang_vel
        self.obs[3:6] = grav
        self.obs[6:9] = np.asarray(cmd, dtype=np.float32)[:3] * CMD_SCALE * MAX_CMD
        self.obs[9:9 + NUM_ACTIONS] = qj
        self.obs[9 + NUM_ACTIONS:9 + 2 * NUM_ACTIONS] = dqj
        self.obs[9 + 2 * NUM_ACTIONS:9 + 3 * NUM_ACTIONS] = self.action
        self.obs[9 + 3 * NUM_ACTIONS] = np.sin(2 * np.pi * phase)
        self.obs[9 + 3 * NUM_ACTIONS + 1] = np.cos(2 * np.pi * phase)
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(self.obs).unsqueeze(0)).detach().numpy().squeeze().astype(np.float32)
        self.counter += 1
        target = self.default_angles.copy()
        target[:NUM_ACTIONS] = self.default_angles[:NUM_ACTIONS] + self.action * ACTION_SCALE
        return target  # 17 hauts tenus à la pose par défaut (zéros)

    def spawn_mujoco(self, m, d) -> None:
        """Spawn au sol (même scan que homie_lane.spawn) avec la pose par défaut motion."""
        import mujoco
        from rpl_lane import BODY_JOINT_NAMES
        if m.njnt == 1 + 29:
            qadr = np.arange(7, 7 + 29, dtype=int)
        else:
            jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in BODY_JOINT_NAMES]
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
