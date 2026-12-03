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
Conditions d'arrêt de _verifs / _surveiller_ecart (surveillées, pas forcément déclenchées) :
  - inclinaison > 1.0 rad (l.397-403, inclinaison_max g1 = 1.0 l.80)
  - gyro max > 6.0 rad/s (l.405-407, gyro_max=6.0 l.143)
  - max |dq mesuré| > 10.0 rad/s pendant 3 cycles consécutifs (l.408-415, DQ_MESURE_CYCLES l.91)
  - écart |q_cmd - q_mes| > 1.0 rad pendant > 1.0 s (l.435-443, ECART_DUREE l.90)
"""
import math
import time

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
        # surveillance des conditions d'arrêt du garde (valeurs max atteintes)
        self.incl_max = 0.0
        self.gyro_max_obs = 0.0
        self.dq_mes_max = 0.0
        self.ecart_max = 0.0
        self._dq_cycles = 0
        self._ecart_depuis = {}
        self.stops = set()       # raisons d'arrêt qui auraient déclenché
        self.on_stop = None      # callback(raison) appelé si un critère d'arrêt déclenche
        self.INCL_MAX = 1.0      # l.80
        self.GYRO_MAX = 6.0      # l.143
        self.DQ_MES_MAX = 10.0   # l.143
        self.DQ_CYCLES = 3       # l.91
        self.ECART_MAX = 1.0     # l.144
        self.ECART_DUREE = 1.0   # l.90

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
        self._check_stops(c)     # conditions d'arrêt de _verifs/_surveiller_ecart
        self.backend.write_cmd(c)

    def _check_stops(self, c):
        st = self.backend.read_state()
        if st is None:
            return
        now = time.monotonic()
        w, x, y, z = (float(v) for v in st["imu_quaternion"])
        n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
        incl = math.acos(max(-1.0, min(1.0, 1 - 2 * ((x / n) ** 2 + (y / n) ** 2))))  # l.119-127
        self.incl_max = max(self.incl_max, incl)
        if incl > self.INCL_MAX:
            self.stops.add("inclinaison")                                          # l.399-403
            if self.on_stop: self.on_stop("inclinaison")
        g = max(abs(float(v)) for v in st["imu_gyroscope"])
        self.gyro_max_obs = max(self.gyro_max_obs, g)
        if g > self.GYRO_MAX:
            self.stops.add("gyro")                                                 # l.405-407
            if self.on_stop: self.on_stop("gyro")
        dq = np.abs(np.asarray(st["joint_dq"], dtype=np.float64))
        self.dq_mes_max = max(self.dq_mes_max, float(dq.max()))
        if float(dq.max()) > self.DQ_MES_MAX:
            self._dq_cycles += 1
            if self._dq_cycles >= self.DQ_CYCLES:
                self.stops.add("dq_mesure")                                        # l.408-415
                if self.on_stop: self.on_stop("dq_mesure")
        else:
            self._dq_cycles = 0
        q_mes = np.asarray(st["joint_q"], dtype=np.float64)
        for i in range(29):
            e = abs(float(c["q"][i]) - float(q_mes[i]))
            self.ecart_max = max(self.ecart_max, e)
            if e > self.ECART_MAX:
                t = self._ecart_depuis.setdefault(i, now)
                if now - t > self.ECART_DUREE:
                    self.stops.add("ecart")                                        # l.435-443
                    if self.on_stop: self.on_stop("ecart")
            else:
                self._ecart_depuis.pop(i, None)

    def advance(self, dt):
        return self.backend.advance(dt)

    def close(self):
        return self.backend.close()
