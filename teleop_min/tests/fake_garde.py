"""TESTS UNIQUEMENT — jamais avec --robot.

FakeGarde : même API publique que garde_bas_niveau.Garde (demarrer, nouvelle_commande,
envoyer, etat, positions, actif, arreter, fermer, raison, kp_max, kd_max, indices),
sans aucun réseau. Enregistre toutes les commandes reçues via envoyer().
"""
import time
from types import SimpleNamespace


class _Motor:
    def __init__(self):
        self.mode = 0
        self.q = self.dq = self.kp = self.kd = self.tau = 0.0


class _Cmd:
    def __init__(self):
        self.motor_cmd = [_Motor() for _ in range(35)]
        self.mode_pr = 0
        self.crc = 0


class FakeGarde:
    # mêmes plafonds que le garde réel pour g1 (garde_bas_niveau.ROBOTS["g1"])
    KP_MAX = [150] * 12 + [100] * 3 + [60] * 14
    KD_MAX = 5.0

    def __init__(self, robot="g1", vitesse_cible_max=3.0, etat=None, **kw):
        assert robot == "g1"
        self.robot = robot
        self.vitesse_cible_max = vitesse_cible_max
        self.kp_max = list(self.KP_MAX)
        self.kd_max = self.KD_MAX
        self.indices = list(range(29))
        self.raison = None
        self._actif = True
        self._etat = etat
        self._t_etat = time.monotonic()
        self.recus = []          # copies des commandes envoyées
        self.demarre = False
        self.ferme = False

    # ---------- API publique (identique au garde) ----------
    def demarrer(self, attente=2.0):
        self.demarre = True

    def nouvelle_commande(self):
        return _Cmd()

    def envoyer(self, cmd):
        if not self._actif:
            return
        c = _Cmd()
        for i in self.indices:
            s, d = cmd.motor_cmd[i], c.motor_cmd[i]
            d.mode, d.q, d.dq, d.kp, d.kd, d.tau = s.mode, s.q, s.dq, s.kp, s.kd, s.tau
        c.mode_pr = cmd.mode_pr
        self.recus.append((time.monotonic(), c))

    def etat(self):
        return self._etat

    def positions(self):
        if self._etat is None:
            return None
        return [m.q for m in self._etat.motor_state]

    def actif(self):
        return self._actif

    def arreter(self, raison="demande"):
        if self._actif:
            self.raison = raison
            self._actif = False

    def fermer(self, duree=1.0):
        self.ferme = True
        self._actif = False
