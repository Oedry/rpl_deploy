# PROVENANCE : adapté de rpl_deploy@origin/dev/teleop_min_docker — teleop_min/policy_fastsac.py
#   (FastsacPolicy, contrat holosoma g1-29dof-loco 100 % sourcé, voir son en-tête) et
#   teleop_min/adapter_mujoco.py (state dict, mapping par nom via actuators.py).
#   Adaptation deploy_mujoco : classe FastsacLane exposant la MÊME interface que
#   rpl_lane.RplLane (spawn/step/last_action/mask_arms_obs) pour être branchée dans
#   controllers/locomotion.py sans toucher au reste.
"""fastsac_lane.py — Lane fastsac (g1-29dof-loco) derrière l'interface RplLane.

Différences contractuelles avec RplLane (voir docs/FASTSAC_INTEGRATION.md) :
  - PAS de recul : vx clampé à [0, 0.5] m/s (policy validée uniquement vx >= 0) ;
  - PAS de commande de hauteur (base_height), de taille (waist_dofs) ni de flag
    stand : arguments ignorés avec un avertissement unique ;
  - gains PD (kp/kd 29 valeurs) lus dans les MÉTADONNÉES ONNX et vérifiés contre
    le YAML (erreur explicite en cas d'écart) ;
  - mapping actionneurs PAR NOM via build_rpl_actuator_mapping (protège les
    actionneurs de base libre fx..tz), jamais de slices fixes qpos[7:36] ;
  - mask_arms_obs : dof_pos/dof_vel/last_action des 14 DDL bras (indices 15..28)
    remplacés par la valeur "pose par défaut" dans l'observation, comme RplLane.
"""

import os

import mujoco
import numpy as np

from rpl_lane import BODY_JOINT_NAMES
from rpl_actuators import build_rpl_actuator_mapping
from policy_fastsac import FastsacPolicy, DEFAULT29

# Indices des 14 DDL bras dans l'ordre contrat (épaules/coudes/poignets G+D).
ARM_IDX = np.arange(15, 29, dtype=int)

# Plages de commande validées côté source (teleop_min/runtime.py RuntimeConfig ;
# vx_min = 0.0 : AUCUN recul). Le slew [3.0, 1.5, 4.0]/s est déjà appliqué en amont
# par LocomotionController (RATE), identique au harness source.
CMD_MIN = np.array([0.0, -0.4, -0.8], dtype=np.float64)
CMD_MAX = np.array([0.5, 0.4, 0.8], dtype=np.float64)


class FastsacLane:
    """Contrôleur fastsac g1-29dof-loco, interface identique à RplLane."""

    def __init__(self, policy_path: str, config: dict, m, d):
        self.m = m
        self.policy_path = policy_path
        self.policy = FastsacPolicy(policy_path, config)
        self.default_angles = self.policy.default_angles.copy()  # pose fastsac (≠ STAND RPL)
        self.action_scale = float(config.get("action_scale", 0.25))

        # kp/kd du YAML DOIVENT être ceux de l'ONNX (mauvais gains -> instabilité).
        kps_yaml = np.array(config["kps"], dtype=np.float32)
        kds_yaml = np.array(config["kds"], dtype=np.float32)
        if kps_yaml.shape != (29,) or kds_yaml.shape != (29,):
            raise ValueError(
                f"[FASTSAC] kps/kds du YAML doivent avoir 29 valeurs "
                f"(kp={kps_yaml.shape}, kd={kds_yaml.shape})")
        if not (np.allclose(kps_yaml, self.policy.kps29, atol=1e-3)
                and np.allclose(kds_yaml, self.policy.kds29, atol=1e-3)):
            diff_kp = float(np.max(np.abs(kps_yaml - self.policy.kps29)))
            diff_kd = float(np.max(np.abs(kds_yaml - self.policy.kds29)))
            raise ValueError(
                "[FASTSAC] kps/kds du YAML != métadonnées ONNX "
                f"(écart max kp={diff_kp:.4f}, kd={diff_kd:.4f}). "
                "Copier les gains de l'ONNX dans le YAML : les gains RPL rendent la "
                "policy fastsac instable.")

        # Mapping actionneurs PAR NOM validé (jamais de slices fixes) : même
        # construction que run_sim pour rpl, réutilisée pour adresser qpos/dof.
        self.mapping = build_rpl_actuator_mapping(m, BODY_JOINT_NAMES)
        self.qposadr = self.mapping.qpos_adr
        self.dofadr = self.mapping.dof_adr

        # Interface LocomotionController : forme (1, 29) comme RplLane.
        self.last_action = np.zeros((1, 29), dtype=np.float32)
        self.mask_arms_obs = False
        self._warned_unsupported = False

    # ------------------------------------------------------------------ spawn
    def spawn(self, d, spawn_z, spawn_xy=(0.0, 0.0)):
        """Spawn au sol, pieds au contact, pose par défaut fastsac (xy paramétrable,
        contrairement à policy_fastsac.spawn_mujoco qui code (0,0) en dur)."""
        d.qpos[0:7] = (float(spawn_xy[0]), float(spawn_xy[1]), float(spawn_z),
                       1.0, 0.0, 0.0, 0.0)
        d.qpos[7:] = 0.0  # joints hors contrat (mains 43 dof) à zéro
        d.qpos[self.qposadr] = self.default_angles
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(self.m, d)
        # Descente jusqu'au contact : identique à spawn_mujoco (teleop_min).
        for dz in np.arange(0.0, -0.30, -0.0005):
            d.qpos[2] = float(spawn_z) + dz
            mujoco.mj_forward(self.m, d)
            if d.ncon > 0:
                d.qpos[2] = float(spawn_z) + dz + 0.001
                break
        mujoco.mj_forward(self.m, d)
        self.policy.reset(None)

    # ------------------------------------------------------------------- step
    def step(self, d, cmd, base_height=None, waist_dofs=None, stand=None):
        """Un tick policy 50 Hz. Retourne target_dof_pos (29) = default + 0.25*clip(a,±100).
        base_height / waist_dofs / stand ne font pas partie du contrat fastsac :
        ignorés avec un avertissement unique."""
        if (base_height is not None or waist_dofs is not None or stand is not None) \
                and not self._warned_unsupported:
            self._warned_unsupported = True
            print("[FASTSAC] base_height/waist_dofs/stand ignorés : la policy fastsac "
                  "n'a pas ces commandes (pas d'accroupissement ni de waist).", flush=True)

        c = np.clip(np.asarray(cmd, dtype=np.float64)[:3], CMD_MIN, CMD_MAX)
        # Pas de recul : vx clampé >= 0 (la manette peut demander -vx, fastsac n'est
        # pas validé en arrière -> on borne à la stance).
        c[0] = max(c[0], 0.0)

        q = np.asarray(d.qpos[self.qposadr], dtype=np.float64)
        dq = np.asarray(d.qvel[self.dofadr], dtype=np.float64)
        if self.mask_arms_obs:
            # bras vus en pose par défaut (offset 0, vitesse 0) — comme RplLane ;
            # les vrais bras restent pilotés par l'arbiter (ARM_MANIP_POSE).
            q = q.copy(); q[ARM_IDX] = self.default_angles[ARM_IDX]
            dq = dq.copy(); dq[ARM_IDX] = 0.0
            self.policy.last_action[ARM_IDX] = 0.0  # obs "actions" des bras à 0 ce tick
        state = {
            "joint_q": q,
            "joint_dq": dq,
            "base_ang_vel": np.asarray(d.qvel[3:6], dtype=np.float64),
            "base_quat": np.asarray(d.qpos[3:7], dtype=np.float64),  # w,x,y,z
        }
        target = self.policy.step(state, c)

        # Garde-fou : NaN/Inf -> repli sûr sur la pose par défaut, jamais un plantage
        # silencieux (une action NaN donnerait des torques NaN et une chute inexpliquée).
        if not np.all(np.isfinite(target)):
            print("[FASTSAC] ALERTE : action non finie (NaN/Inf) — repli sur la pose "
                  "par défaut, policy réinitialisée.", flush=True)
            self.policy.last_action[:] = 0.0
            self.policy.phase[:] = (0.0, np.pi)
            self.policy.is_standing = False
            target = self.default_angles.copy()
            action = np.zeros((1, 29), dtype=np.float32)
        else:
            action = self.policy.last_action.reshape(1, 29).copy()

        self.last_action = action  # action BRUTE clipée (forme (1,29) comme RplLane)
        return target
