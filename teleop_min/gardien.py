# PROVENANCE (mission M-PACK) : dérivé de rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4
#   deploy/deploy_mujoco/controllers/locomotion.py (gardien / sécurité, 100 % ADDITIF,
#   flag --gardian OFF par défaut). La version originale importe torch UNIQUEMENT pour
#   son chemin de policy TorchScript (lignes 8/169/695) — ce chemin est SUPPRIMÉ ici
#   (règle SANS torch de la mission) ; la logique de garde, elle, est reprise telle quelle :
#   le gardien ne JAMAIS ajoute de consigne, il ne fait que plafonner/mettre à zéro.
# Sémantique (seuils dérivés des constantes de chute du runtime, FALL_Z=0.30 / FALL_RP=0.8,
# identiques aux tests M1 headless) :
#   - zone CRITIQUE (z < z_crit ou |roll|/|pitch| > rp_crit) -> consignes à zéro (arrêt)
#   - zone AVERTISSEMENT (z < z_warn ou |roll|/|pitch| > rp_warn) -> vx plafonné, pas de
#     latéral ni de rotation (même esprit que le plafond vx du gardien escaliers)
from __future__ import annotations  # §13 : compat Python 3.8

import numpy as np

from runtime import FALL_Z, FALL_RP, quat_to_rpy


class Gardien:
    """Gardien de sécurité optionnel (off par défaut), branché entre téléop et runtime."""

    def __init__(self, z_warn: float = 0.45, rp_warn: float = 0.45,
                 z_crit: float = FALL_Z, rp_crit: float = FALL_RP,
                 cap_vx_warn: float = 0.20):
        self.z_warn = float(z_warn)
        self.rp_warn = float(rp_warn)
        self.z_crit = float(z_crit)
        self.rp_crit = float(rp_crit)
        self.cap_vx_warn = float(cap_vx_warn)
        self.active = False  # dernier état de garde (pour le log)

    def process(self, state: dict | None, cmd) -> np.ndarray:
        c = np.asarray(cmd, dtype=np.float64).reshape(3).copy()
        if state is None:
            return c
        z = float(state["base_pos"][2])
        has_z = bool(state.get("has_base_pos", True))  # §7 : z non mesuré en DDS réel
        roll, pitch, _ = quat_to_rpy(state["base_quat"])
        rp = max(abs(roll), abs(pitch))
        if (has_z and z < self.z_crit) or rp > self.rp_crit:
            self.active = True
            return np.zeros(3, dtype=np.float64)          # arrêt : consignes zéro
        if (has_z and z < self.z_warn) or rp > self.rp_warn:
            self.active = True
            c[0] = float(np.clip(c[0], 0.0, self.cap_vx_warn))  # vx plafonné
            c[1] = 0.0                                          # pas de latéral
            c[2] = 0.0                                          # pas de rotation
            return c
        self.active = False
        return c


class GardienTeleop:
    """Wrapper : teleop -> gardien -> runtime (même API read(now) que le téléop).

    L'état courant est lu via `state_box` (liste à 1 élément) alimentée par le wrapper
    du backend.read_state posé dans run.py — le runtime lui-même n'est pas modifié.
    """

    def __init__(self, teleop, state_box: list, gardien: Gardien | None = None):
        self.teleop = teleop
        self.state_box = state_box
        self.gardien = gardien or Gardien()

    def read(self, now: float):
        raw, t_update = self.teleop.read(now)
        state = self.state_box[0] if self.state_box else None
        return tuple(self.gardien.process(state, raw)), t_update

    def close(self):
        self.teleop.close()
