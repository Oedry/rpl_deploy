# PROVENANCE (mission M-PACK) : copié depuis rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4 — deploy/deploy_mujoco/rpl_actuators.py. renommé rpl_actuators.py -> actuators.py, inchangé sinon.
"""rpl_actuators.py — construction VALIDÉE du mapping politique -> actionneurs MuJoCo.

Remplace la construction conditionnelle de run_sim.py (branche `m.njnt > 1 + ndof`,
écriture positionnelle `ctrl[:29]` sinon) qui envoyait les torques articulaires du
G1 29 dof dans les six actionneurs de base libre `fx..tz` (indices ctrl 0-5, forces
NON BORNÉES sur floating_base_joint) : cause racine n°1 des chutes mesurée dans
REPORT_STABILITY_INVESTIGATION.md.

Règles (voir docs/M4_ACTUATOR_REFERENCE.md) :
  - mapping PAR NOM : joint du contrat RPL -> actionneur via actuator_trnid,
    jamais par ordre ni par njnt ;
  - transmissions joint uniquement (mjTRN_JOINT) ;
  - joint absent, actionneur absent ou ambigu (2 actionneurs sur un joint)
    -> RplMappingError explicite au démarrage ;
  - protection base libre : un actionneur ciblant un joint mjJNT_FREE n'est
    jamais retenu ; ses indices sont exposés dans base_actuator_ids.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


class RplMappingError(RuntimeError):
    """Mapping politique -> actionneurs impossible : erreur explicite, jamais un repli silencieux."""


@dataclass
class RplActuatorMapping:
    """Résultat validé : adresses qpos/dof et indices ctrl par sortie de politique."""

    ctrl_idx: np.ndarray          # (ndof,) indice ctrl de chaque sortie, -1 interdit (validé)
    qpos_adr: np.ndarray          # (ndof,) adresses qpos des joints du contrat
    dof_adr: np.ndarray           # (ndof,) adresses dof des joints du contrat
    joint_names: list             # noms des joints, ordre du contrat
    actuator_names: list          # nom de l'actionneur retenu pour chaque sortie
    base_actuator_ids: list       # indices ctrl des actionneurs de base libre (à laisser à 0)
    model_actuators: int          # m.nu (diagnostic)

    def apply(self, d, tau: np.ndarray) -> None:
        """Écrit tau aux indices ctrl validés uniquement. Base libre et non-mappés intacts."""
        d.ctrl[self.ctrl_idx] = tau


def _actuator_joint_id(m, act_id: int) -> int:
    """Joint piloté par l'actionneur si transmission mjTRN_JOINT, sinon -1."""
    if int(m.actuator_trntype[act_id]) != int(mujoco.mjtTrn.mjTRN_JOINT):
        return -1
    return int(m.actuator_trnid[act_id, 0])


def build_rpl_actuator_mapping(m, body_joint_names) -> RplActuatorMapping:
    """Construit et valide le mapping par nom pour le modèle MuJoCo `m`.

    Lève RplMappingError sur : joint du contrat absent, joint sans actionneur,
    actionneur ambigu, ou actionneur de base libre. Ne retombe JAMAIS sur un
    mapping positionnel.
    """
    n = len(body_joint_names)
    # Actionneurs de base libre (joint mjJNT_FREE) : protégés, jamais mappés.
    base_actuator_ids = []
    joints_of_act = np.full(m.nu, -1, dtype=int)
    for a in range(m.nu):
        jid = _actuator_joint_id(m, a)
        joints_of_act[a] = jid
        if jid >= 0 and int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            base_actuator_ids.append(a)
    base_set = set(base_actuator_ids)

    ctrl_idx = np.full(n, -1, dtype=int)
    qpos_adr = np.full(n, -1, dtype=int)
    dof_adr = np.full(n, -1, dtype=int)
    actuator_names = []
    for i, jname in enumerate(body_joint_names):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise RplMappingError(
                f"[RPL-ACT] joint du contrat absent du modèle : '{jname}' "
                f"(mapping refusé, aucun repli positionnel)")
        # Actionneurs joints pilotant ce joint.
        acts = [a for a in range(m.nu) if joints_of_act[a] == jid]
        if not acts:
            raise RplMappingError(
                f"[RPL-ACT] aucun actionneur (mjTRN_JOINT) ne pilote '{jname}' "
                f"(mapping refusé, aucun repli positionnel)")
        if len(acts) > 1:
            names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or str(a) for a in acts]
            raise RplMappingError(
                f"[RPL-ACT] mapping ambigu : {len(acts)} actionneurs pilotent '{jname}' : {names}")
        a = acts[0]
        if a in base_set:
            raise RplMappingError(
                f"[RPL-ACT] actionneur de base libre sélectionné pour '{jname}' — refusé")
        ctrl_idx[i] = a
        qpos_adr[i] = int(m.jnt_qposadr[jid])
        dof_adr[i] = int(m.jnt_dofadr[jid])
        actuator_names.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or str(a))

    if np.any(ctrl_idx < 0):
        raise RplMappingError("[RPL-ACT] sorties non mappées : " +
                              str([body_joint_names[i] for i in range(n) if ctrl_idx[i] < 0]))
    if len(set(ctrl_idx.tolist())) != n:
        raise RplMappingError("[RPL-ACT] collision d'indices ctrl entre sorties")

    return RplActuatorMapping(
        ctrl_idx=ctrl_idx,
        qpos_adr=qpos_adr,
        dof_adr=dof_adr,
        joint_names=list(body_joint_names),
        actuator_names=actuator_names,
        base_actuator_ids=base_actuator_ids,
        model_actuators=int(m.nu),
    )
