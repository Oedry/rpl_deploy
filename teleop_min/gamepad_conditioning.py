# PROVENANCE (mission M-PACK) : copié depuis rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4 — deploy/deploy_real/gamepad_conditioning.py. inchangé.
# CHANGEMENTS (M1.7-P5) : fichier 100 % nouveau (deploy/deploy_real/gamepad_conditioning.py).
# Module de CONDITIONNEMENT manette, branché ENTRE la manette (teleop) et le runtime :
#   teleop -> ConditionedTeleop -> runtime
# Le runtime et ses clamps (vx [0,0.5], vy ±0.4, wz ±0.8) sont inchangés ; le conditionneur
# ne fait que produire des consignes plus propres, JAMAIS au-delà des clamps existants.
#
# Justification des paramètres par MESURE (logs/P5_manette_reelle.csv, 30 s pilotage réel
# Xbox Series S|X, + capture axes brutes 20 s) :
#   - bruit de stick au repos : |axe| <= 0.013 (std ~0) -> la deadzone existante 0.15
#     (teleop, identique harness M1) suffit au repos ; on garde 0.15 (pas de raison de monter).
#   - tremblement de pilotage : std consigne brute vx=0.164, vy=0.124, inversions de signe
#     0.10-0.13 /s, 86 % du temps sous vx<0.1 -> c'est le churn à tuer.
#   - seuil vitesse minimale 0.05 m/s (0.04 rad/s) : sous ce seuil la consigne tombe à 0
#     (86 % du temps sous vx<0.1 est du "presque arrêt" bruyant -> plus de marche à 2 cm/s).
#   - courbe expo 2.0 : douce au centre (précision), progressive en butée.
#   - filtre passe-bas EMA tau=0.15 s (alpha = dt/(tau+dt) ~ 0.118 à 50 Hz) : coupe le
#     tremblement main (> ~1 Hz) avec un retard < 0.15 s, complémentaire du slew-rate
#     [3.0, 1.5, 4.0]/s déjà appliqué par le runtime (source controllers/locomotion.py).
from __future__ import annotations  # §13 : compat Python 3.8

import numpy as np

from limits import VX_MAX, VX_MIN, VY_MAX, VY_MIN, WZ_MAX, WZ_MIN  # §9

# Plages max = clamps existants du runtime (RuntimeConfig) — le conditionneur ne dépasse jamais
CLAMP = {"vx": (VX_MIN, VX_MAX), "vy": (VY_MIN, VY_MAX), "wz": (WZ_MIN, WZ_MAX)}  # §9


class PadConditioner:
    """Conditionne une consigne (vx, vy, wz) : seuil min -> expo -> EMA -> clamp."""

    def __init__(self, min_speed=(0.05, 0.05, 0.04), expo=2.0, tau=0.15, dt=0.02):
        self.min_speed = np.asarray(min_speed, dtype=np.float64)
        self.expo = float(expo)
        self.tau = float(tau)
        self.dt = float(dt)
        self.alpha = self.dt / (self.tau + self.dt)
        self._ema = np.zeros(3, dtype=np.float64)

    def reset(self):
        self._ema[:] = 0.0

    def process(self, cmd) -> np.ndarray:
        v = np.asarray(cmd, dtype=np.float64).reshape(3)
        # 1) seuil de vitesse minimale : sous le seuil -> 0 (plus de marche à 2 cm/s)
        v = np.where(np.abs(v) < self.min_speed, 0.0, v)
        # 2) courbe expo par axe, normalisée sur le clamp : douce au centre, butée progressive
        out = np.zeros(3, dtype=np.float64)
        for i, k in enumerate(("vx", "vy", "wz")):
            lo, hi = CLAMP[k]
            full = hi if v[i] >= 0 else -lo       # amplitude pleine échelle dans ce sens
            if full <= 0 or v[i] == 0.0:
                continue
            mag = min(abs(v[i]) / full, 1.0)       # 0..1
            out[i] = np.sign(v[i]) * (mag ** self.expo) * full
        # 3) filtre passe-bas EMA (tau justifié en en-tête)
        self._ema = self.alpha * out + (1.0 - self.alpha) * self._ema
        # 4) clamp final (sécurité, = clamps runtime)
        for i, k in enumerate(("vx", "vy", "wz")):
            lo, hi = CLAMP[k]
            self._ema[i] = float(np.clip(self._ema[i], lo, hi))
        return self._ema.copy()


class ConditionedTeleop:
    """Wrapper branché entre la manette et le runtime : teleop -> conditioner -> runtime.

    L'API reste read(now) -> (cmd, t_last_update) : le timestamp de la manette source est
    transmis tel quel (le watchdog silence manette du runtime reste inchangé).
    """

    def __init__(self, teleop, conditioner: PadConditioner | None = None):
        self.teleop = teleop
        self.conditioner = conditioner or PadConditioner()

    def read(self, now: float):
        raw, t_update = self.teleop.read(now)
        return tuple(self.conditioner.process(raw)), t_update

    def close(self):
        self.teleop.close()
