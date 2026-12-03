"""TESTS UNIQUEMENT — jamais avec --robot.

Émulation sim du garde (garde_bas_niveau.Garde) : applique à chaque tick de 2 ms,
sur la commande envoyée au backend sim, les règles de Garde._remplir / _borner_q.
Règles reproduites (lignes de teleop_min/garde_bas_niveau.py) :
  - DT = 0.002 (l.60), _G1_LIM limites q (l.62), _G1_KP plafonds kp (l.75),
    kd_max=5.0 / tau_max=10.0 / vitesse_cible_max (l.80 + __init__)
  - kp = min(max(kp_e, 0.0), kp_max[i])  (l.466)
  - kd = min(max(kd_e, 0.0), kd_max)     (l.467)
  - tau = min(max(tau_e, -tau_max), tau_max) (l.468)
  - q borné à _G1_LIM (l.497) ; si vitesse_cible_max non None :
    |q - q_pub_précédent| <= vitesse_cible_max * DT (l.500-503), q_pub initialisé à la mesure
"""
import math

import numpy as np

# import du garde autorisé ICI UNIQUEMENT (fichier de test)
from garde_bas_niveau import DT, _G1_KP, _G1_LIM  # noqa: F401  (l.60, l.62, l.75)

KD_MAX = 5.0     # garde l.80 (ROBOTS["g1"])
TAU_MAX = 10.0   # Garde.__init__ défaut


class GardeEmulation:
    """Wrapper de backend sim : filtre la commande comme le ferait le garde."""

    def __init__(self, backend, vitesse_cible_max=3.0):
        self.backend = backend
        self.vitesse_cible_max = vitesse_cible_max
        self.kp_max = list(_G1_KP)
        self._q_pub = None       # dernière q publiée (init à la mesure, comme le garde)
        self.n_kp = 0
        self.n_kd = 0
        self.n_q_lim = 0
        self.n_vitesse = 0       # ticks où la limite de vitesse a bridé

    def read_state(self):
        return self.backend.read_state()

    def is_active(self):
        return self.backend.is_active()

    def write_cmd(self, cmd):
        if self._q_pub is None:
            st = self.backend.read_state()
            if st is not None:
                self._q_pub = np.asarray(st["joint_q"], dtype=np.float64).copy()
        c = dict(cmd)
        for arr in ("q", "dq", "tau", "kp", "kd"):
            c[arr] = np.array(cmd[arr], dtype=np.float64).copy()
        for i in range(len(c["q"])):
            kp = min(max(float(c["kp"][i]), 0.0), self.kp_max[i])          # l.466
            kd = min(max(float(c["kd"][i]), 0.0), KD_MAX)                   # l.467
            tau = min(max(float(c["tau"][i]), -TAU_MAX), TAU_MAX)           # l.468
            if kp != c["kp"][i]:
                self.n_kp += 1
            if kd != c["kd"][i]:
                self.n_kd += 1
            c["kp"][i], c["kd"][i], c["tau"][i] = kp, kd, tau
            lo, hi = _G1_LIM[i]                                            # l.497
            qb = min(max(float(c["q"][i]), lo), hi)
            if qb != c["q"][i]:
                self.n_q_lim += 1
            if self.vitesse_cible_max is not None:                          # l.500-503
                pas = self.vitesse_cible_max * DT
                prec = self._q_pub[i] if self._q_pub is not None else qb
                if abs(qb - prec) > pas:
                    self.n_vitesse += 1
                    qb = prec + math.copysign(pas, qb - prec)
            self._q_pub[i] = qb
            c["q"][i] = qb
        self.backend.write_cmd(c)

    def advance(self, dt):
        return self.backend.advance(dt)

    def close(self):
        return self.backend.close()
