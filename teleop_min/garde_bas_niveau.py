"""Garde-fou bas niveau du hackathon : seul programme autorisé à publier sur rt/lowcmd (ou rt/arm_sdk).

Le code de l'équipe ne publie plus lui-même : il remplit un LowCmd_ et le confie au garde (`garde.envoyer(cmd)`,
qui en prend une copie). Le garde republie à 500 Hz une version assainie, et passe en AMORTI (kp=0, kd>0 : le robot
s'affaisse doucement) — de façon verrouillée, sans retour possible — dès que :
  - la télécommande envoie L2+B (lue dans rt/lowstate : marche même pilote Unitree coupé) ;
  - Ctrl-C, SIGTERM ou SIGHUP (connexion SSH perdue) ;
  - rt/lowstate n'arrive plus depuis 0,1 s ;
  - le programme de l'équipe n'a pas appelé envoyer() depuis 0,1 s (boucle plantée / bloquée) ;
  - l'équipe envoie une valeur non finie (NaN / inf) ;
  - un AUTRE programme publie sur le même topic (code qui contourne le garde, 2e PC sur le réseau…) ;
  - inclinaison du tronc > inclinaison_max (chute ; calculée depuis le quaternion IMU) ;
  - vitesse angulaire du tronc > gyro_max (chute, choc) ;
  - vitesse mesurée d'une articulation commandée > dq_mesure_max (emballement) ;
  - une articulation reste à plus de ecart_max de sa consigne pendant 1 s (bloquée, coincée, consigne inatteignable) ;
  - température moteur au-delà des seuils Unitree, ou batterie < soc_min - 5 % ;
  - la durée maximale est atteinte ;
  - erreur interne du garde (il envoie alors une commande d'amorti préparée d'avance).
Et en fonctionnement normal il impose : CRC, mode_machine (hg), kp/kd/tau/dq bornés, q borné aux limites des
articulations, vitesse de variation de la consigne q bornée (pas de saut de posture), moteurs inutilisés à zéro.
Au démarrage il refuse si : pas de rt/lowstate, pilote Unitree actif, quelqu'un publie déjà sur le topic, batterie
< soc_min, moteur déjà trop chaud.

Usage minimal (Python 3.8+, après ChannelFactoryInitialize) :

    from garde_bas_niveau import Garde
    garde = Garde("go2")                    # "go2" | "a2" | "g1" | "g1d" ; sim=True en simulation
    garde.demarrer()                        # vérifications de départ (voir ci-dessus)
    cmd = garde.nouvelle_commande()
    q0 = garde.positions()                  # positions mesurées
    while garde.actif():
        ... remplir cmd.motor_cmd[i].q/dq/kp/kd/tau ...
        garde.envoyer(cmd)
        time.sleep(0.002)
    garde.fermer()                          # amorti 1 s puis arrêt + bilan (appelé aussi automatiquement à la sortie)

Bras du G1 en gardant la marche : Garde("g1", topic="rt/arm_sdk") ; seuls la taille et les bras (12..28) sont
transmis, et l'arrêt ramène le poids (motor_cmd[29].q) à 0 en 1 s, ce qui rend les bras au contrôleur Unitree.

Limites : valeurs par défaut ci-dessous (exemples officiels + marge ; seuils de chute/vitesse/température =
sdk/unitree_sdk2/include/unitree/robot/g1/common/terminations.hpp). Un mentor peut les relâcher explicitement
(ex. vitesse_cible_max=None pour une politique RL, None désactive un critère) — jamais l'équipe seule.
Sources : sdk/unitree_sdk2_python/example/*/low_level, sdk/unitree_rl_gym/deploy/deploy_real/common/,
sdk/unitree_mujoco/unitree_robots/*/*.xml (limites), fiches/<robot>.md §5.
Ce que le garde NE PEUT PAS faire : survivre à un kill -9 / plantage de l'interpréteur (le robot garde alors la
dernière commande reçue) → télécommande toujours en main d'un mentor.
"""
import atexit
import collections
import math
import signal
import struct
import threading
import time
import traceback

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.utils.crc import CRC

DT = 0.002  # 500 Hz

_G1_LIM = [  # rad, sdk/unitree_mujoco/unitree_robots/g1/g1_29dof.xml (ordre DDS 0..28)
    (-2.5307, 2.8798), (-0.5236, 2.9671), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    (-2.5307, 2.8798), (-2.9671, 0.5236), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    (-2.618, 2.618), (-0.52, 0.52), (-0.52, 0.52),
    (-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944), (-1.97222, 1.97222), (-1.61443, 1.61443), (-1.61443, 1.61443),
    (-3.0892, 2.6704), (-2.2515, 1.5882), (-2.618, 2.618), (-1.0472, 2.0944), (-1.97222, 1.97222), (-1.61443, 1.61443), (-1.61443, 1.61443),
]
_GO2_LIM = [(-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776)] * 2 + \
           [(-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776)] * 2  # go2.xml : FR, FL, RR, RL
_A2_LIM = [(-1.01, 1.01), (-2.34, 3.15), (-2.77, -0.54)] * 2 + \
          [(-1.01, 1.01), (-1.56, 3.94), (-2.77, -0.54)] * 2              # a2.xml

# kp max par articulation : exemples officiels × ~1,5 (G1 : RL deploy g1.yaml pour les jambes).
_G1_KP = [150] * 12 + [100] * 3 + [60] * 14
ROBOTS = {
    #        famille, indices utilisés,                 limites,  kp max,     kd max, kd amorti, inclinaison max (rad)
    "go2": ("go", list(range(12)),                       _GO2_LIM, [80] * 12,  8.0,    3.0,       0.8),
    "a2":  ("hg", list(range(12)),                       _A2_LIM,  [60] * 12,  6.0,    5.0,       0.8),  # gains A2 NON DOCUMENTÉS
    "g1":  ("hg", list(range(29)),                       _G1_LIM,  _G1_KP,     5.0,    8.0,       1.0),  # 1.0 = terminations.hpp
    "g1d": ("hg", [12] + list(range(14, 29)),            _G1_LIM,  _G1_KP,     5.0,    3.0,       1.0),  # ordre G1 ; 0-11 et 13 vides
}
BRAS_G1 = list(range(12, 29))  # rt/arm_sdk : taille + bras (exemple officiel g1_arm7_sdk_dds_example)
POS_STOP = 2.146e9   # q « ne pas asservir en position » (unitree_legged_const)
VEL_STOP = 16000.0   # dq « ne pas asservir en vitesse »
BIT_L2, BIT_B = 5, 9  # octets 2-3 de wireless_remote (même codage go/hg : sdk example/wireless_controller)
# Températures moteur (°C) : hg = terminations.hpp (carter [0] 85, bobinage [1] 120) ; go = un seul capteur,
# même seuil que le carter (prudent, non documenté pour le Go2).
TEMP_CARTER_MAX, TEMP_BOBINAGE_MAX, TEMP_GO_MAX = 85, 120, 85
ECART_DUREE = 1.0       # s au-delà de ecart_max avant arrêt
DQ_MESURE_CYCLES = 3    # cycles consécutifs au-delà de dq_mesure_max avant arrêt (évite un pic de bruit)


def _fini(*vals):
    return all(math.isfinite(v) for v in vals)


def _quat_normalise(imu):
    w, x, y, z = (float(v) for v in imu.quaternion)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(n) or n < 0.5:
        return None
    return w / n, x / n, y / n, z / n


def roulis_tangage(imu):
    """Roulis et tangage (rad) calculés depuis imu.quaternion (w, x, y, z), toujours rempli — y compris par la
    sim MuJoCo Python, qui laisse imu.rpy à zéro, et sur Milo, où rpy est à zéro dans rt/sportmodestate.
    Repli sur imu.rpy seulement si le quaternion est vide (norme ~0)."""
    q = _quat_normalise(imu)
    if q is None:
        return float(imu.rpy[0]), float(imu.rpy[1])
    w, x, y, z = q
    roulis = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    tangage = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roulis, tangage


def inclinaison(imu):
    """Angle (rad) entre l'axe vertical du tronc et la verticale, quel que soit le cap — même critère que
    bad_orientation() de terminations.hpp. Repli sur rpy si le quaternion est vide."""
    q = _quat_normalise(imu)
    if q is None:
        r, p = float(imu.rpy[0]), float(imu.rpy[1])
        return math.acos(max(-1.0, min(1.0, math.cos(r) * math.cos(p))))
    _, x, y, _ = q
    return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))


def _types(famille):
    if famille == "go":
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_ as Defaut
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
    else:
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as Defaut
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    return Defaut, LowCmd_, LowState_


class Garde:
    def __init__(self, robot, topic="rt/lowcmd", sim=False, famille=None,
                 vitesse_cible_max=3.0, tau_max=10.0, inclinaison_max="defaut", duree_max=None,
                 kp_max=None, verifier_pilote=True, dq_max=3.0, dq_mesure_max=10.0, gyro_max=6.0,
                 ecart_max=1.0, soc_min=20, surveiller_autres=True):
        if robot not in ROBOTS:
            raise ValueError("robot inconnu : %r (go2, a2, g1, g1d)" % robot)
        fam, self.indices, self.lim, kp, self.kd_max, self.kd_amorti, incl = ROBOTS[robot]
        if sim and robot == "a2":
            fam = "go"  # la sim Python sert l'A2 en IDL unitree_go (fiches/a2.md §0.9)
        self.bras = topic == "rt/arm_sdk"
        if self.bras:
            if robot != "g1":
                raise ValueError("rt/arm_sdk : G1 uniquement")
            self.indices = BRAS_G1
        self.robot, self.famille, self.topic, self.sim = robot, famille or fam, topic, sim
        self._indices_set = set(self.indices)
        self.kp_max = [kp_max] * len(kp) if kp_max is not None else kp
        self.vitesse_cible_max, self.tau_max, self.duree_max = vitesse_cible_max, tau_max, duree_max
        self.dq_max, self.dq_mesure_max, self.gyro_max, self.ecart_max = dq_max, dq_mesure_max, gyro_max, ecart_max
        self.soc_min, self.surveiller_autres = soc_min, surveiller_autres
        self.inclinaison_max = incl if inclinaison_max == "defaut" else inclinaison_max
        self.verifier_pilote = verifier_pilote and topic == "rt/lowcmd" and robot != "g1d" and not sim
        self._Defaut, self._LowCmd, self._LowState = _types(self.famille)
        self._crc = CRC()
        self._verrou = threading.Lock()
        self._etat = None
        self._t_etat = 0.0
        self._cmd_equipe = None     # copie : {i: (mode, q, dq, kp, kd, tau)}, "mode_pr", "poids"
        self._t_equipe = 0.0
        self._q_pub = None
        self._poids = 0.0
        self._arret = threading.Event()
        self._fin = threading.Event()
        self._fermeture = False
        self.raison = None
        self._compteurs = {}
        self._t0 = None
        self._thread = None
        self._crc_file = collections.deque()  # CRC des ~2 dernières secondes publiées (détection d'un autre publieur)
        self._crc_compte = {}
        self._etrangers = 0
        self._ecart_depuis = {}     # i -> instant où l'écart consigne/mesure a dépassé ecart_max
        self._dq_cycles = 0
        self._soc = None
        self._erreurs_vues = set()
        self._bilan = {"periode_max_ms": 0.0, "ecart_max_rad": 0.0, "incl_max_rad": 0.0, "temp_max": 0, "soc_min": None}

    # ---------- API équipe ----------
    def nouvelle_commande(self):
        return self._Defaut()

    def positions(self):
        with self._verrou:
            return [m.q for m in self._etat.motor_state] if self._etat else None

    def etat(self):
        with self._verrou:
            return self._etat

    def envoyer(self, cmd):
        """Prend une COPIE de la commande (l'équipe peut modifier cmd juste après sans effet de bord)."""
        if self._arret.is_set():
            return
        copie = {}
        for i in self.indices:
            s = cmd.motor_cmd[i]
            v = (int(s.mode), float(s.q), float(s.dq), float(s.kp), float(s.kd), float(s.tau))
            if not _fini(*v[1:]):
                self.arreter("valeur non finie (NaN/inf) pour le moteur %d : %s" % (i, v[1:]))
                return
            copie[i] = v
        copie["mode_pr"] = int(getattr(cmd, "mode_pr", 0))
        if self.bras:
            poids = float(cmd.motor_cmd[29].q)
            if not _fini(poids):
                self.arreter("poids arm_sdk non fini")
                return
            copie["poids"] = poids
        with self._verrou:
            self._cmd_equipe = copie
            self._t_equipe = time.monotonic()

    def actif(self):
        return not self._arret.is_set()

    def arreter(self, raison="demande"):
        if not self._arret.is_set():
            self.raison = raison
            self._arret.set()
            print("[garde] ARRÊT : %s -> %s" % (raison, "poids bras -> 0" if self.bras else "amorti"), flush=True)

    # ---------- cycle de vie ----------
    def demarrer(self, attente=2.0):
        self._sub = ChannelSubscriber("rt/lowstate", self._LowState)
        self._sub.Init(self._sur_etat, 10)
        t = time.monotonic()
        while self._etat is None:
            if time.monotonic() - t > attente:
                raise RuntimeError("[garde] aucun rt/lowstate (%s) en %.0f s : interface/domaine/robot ?" % (self.famille, attente))
            time.sleep(0.01)
        self._abonner_batterie()
        if self.verifier_pilote:
            self._verifier_pilote()
        if self.surveiller_autres:
            self._sub_cmd = ChannelSubscriber(self.topic, self._LowCmd)
            self._sub_cmd.Init(self._sur_cmd_vue, 10)
            time.sleep(0.3)
            if self._etrangers:
                raise RuntimeError("[garde] un autre programme publie déjà sur %s (%d messages en 0,3 s) : l'arrêter "
                                   "(autre PC sur le réseau ? ancien programme ? pilote ?) avant de démarrer." % (self.topic, self._etrangers))
        self._verifier_depart()
        self._pub = ChannelPublisher(self.topic, self._LowCmd)
        self._pub.Init()
        self._cmd = self._Defaut()
        self._cmd_amorti = self._preparer_amorti()
        self._q_pub = self.positions()
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, self._sur_signal)
        atexit.register(self.fermer)
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._boucle, name="garde", daemon=True)
        self._thread.start()
        print("[garde] actif : %s, %s, famille %s, arrêt télécommande L2+B" % (self.robot, self.topic, self.famille), flush=True)

    def fermer(self, duree=1.0):
        if self._thread is None or self._fin.is_set() or self._fermeture:
            return
        self._fermeture = True
        self.arreter(self.raison or "fin du programme")
        fin = time.monotonic() + duree
        while time.monotonic() < fin:     # sleep par petits pas : un signal reçu ici n'interrompt pas l'amorti
            time.sleep(0.01)
        self._fin.set()
        self._thread.join(1.0)
        if self._compteurs:
            print("[garde] corrections appliquées : %s" % self._compteurs, flush=True)
        b = self._bilan
        print("[garde] bilan : durée %.1f s, période max %.1f ms, écart consigne/mesure max %.2f rad, "
              "inclinaison max %.2f rad, température max %s °C, batterie min %s %%"
              % (time.monotonic() - self._t0, b["periode_max_ms"], b["ecart_max_rad"], b["incl_max_rad"],
                 b["temp_max"], "?" if b["soc_min"] is None else b["soc_min"]), flush=True)

    # ---------- interne : démarrage ----------
    def _verifier_pilote(self):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        ms = MotionSwitcherClient()
        ms.SetTimeout(3.0)
        ms.Init()
        code, data = ms.CheckMode()
        nom = (data or {}).get("name", "") if code == 0 else None
        if nom:
            raise RuntimeError("[garde] le pilote Unitree « %s » est actif : le couper (ReleaseMode / mode debug) "
                               "avant le bas niveau, sinon deux contrôleurs se disputent les moteurs." % nom)
        if code != 0:
            print("[garde] ⚠️ MotionSwitcher ne répond pas (code %s) : vérifier à la main que le pilote est coupé." % code, flush=True)

    def _abonner_batterie(self):
        if self.famille == "go":
            return  # soc dans rt/lowstate.bms_state
        try:
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import BmsState_
            self._sub_bms = ChannelSubscriber("rt/lf/bmsstate", BmsState_)
            self._sub_bms.Init(self._sur_bms, 1)
            time.sleep(0.2)
        except Exception as e:  # pas bloquant : batterie simplement inconnue
            print("[garde] (batterie hg non lue : %s)" % e, flush=True)

    def _sur_bms(self, msg):
        if msg.soc > 0:
            self._soc = int(msg.soc)

    def _lire_soc(self):
        if self.famille == "go" and self._etat is not None:
            s = int(self._etat.bms_state.soc)
            return s if s > 0 else None   # 0 = non rempli (sim)
        return self._soc

    def _temperatures(self, etat):
        """[(i, température, seuil, nom)] des moteurs commandés."""
        out = []
        for i in self.indices:
            t = etat.motor_state[i].temperature
            if self.famille == "go":
                out.append((i, int(t), TEMP_GO_MAX, "moteur"))
            else:
                out.append((i, int(t[0]), TEMP_CARTER_MAX, "carter"))
                out.append((i, int(t[1]), TEMP_BOBINAGE_MAX, "bobinage"))
        return out

    def _verifier_depart(self):
        etat = self._etat
        soc = self._lire_soc()
        if soc is not None and self.soc_min and soc < self.soc_min:
            raise RuntimeError("[garde] batterie à %d %% (< %d %%) : recharger avant le bas niveau." % (soc, self.soc_min))
        for i, t, seuil, nom in self._temperatures(etat):
            if t > seuil - 10:
                raise RuntimeError("[garde] moteur %d déjà chaud (%s %d °C, seuil %d) : laisser refroidir." % (i, nom, t, seuil))
        if self.inclinaison_max and inclinaison(etat.imu_state) > self.inclinaison_max:
            print("[garde] ⚠️ robot déjà incliné de %.2f rad au départ : l'arrêt pour chute se déclenchera dès le début."
                  % inclinaison(etat.imu_state), flush=True)

    def _preparer_amorti(self):
        """Commande d'amorti complète, CRC compris, construite une fois : envoyée telle quelle si _remplir plante."""
        c = self._Defaut()
        if self.famille == "go":
            c.head[0], c.head[1], c.level_flag, c.gpio = 0xFE, 0xEF, 0xFF, 0
        else:
            c.mode_pr, c.mode_machine = 0, self._etat.mode_machine
        for i, m in enumerate(c.motor_cmd):
            if i in self._indices_set and not self.bras:
                m.mode, m.q, m.dq, m.kp, m.kd, m.tau = 1, (POS_STOP if self.famille == "go" else 0.0), 0.0, 0.0, self.kd_amorti, 0.0
            else:
                m.mode, m.q, m.dq, m.kp, m.kd, m.tau = 0, 0.0, 0.0, 0.0, 0.0, 0.0
        # bras : poids 0 = bras rendus au contrôleur Unitree
        c.crc = self._crc.Crc(c)
        return c

    # ---------- interne : réception ----------
    def _sur_signal(self, signum, _frame):
        deja = self._arret.is_set()
        self.arreter("signal %s" % signal.Signals(signum).name)
        if not deja and not self._fermeture:
            raise KeyboardInterrupt   # 1er signal : sort de la boucle de l'équipe ; les suivants sont ignorés

    def _sur_etat(self, msg):
        with self._verrou:
            self._etat = msg
            self._t_etat = time.monotonic()
        try:
            touches = struct.unpack_from("<H", bytes(msg.wireless_remote), 2)[0]
            if touches & (1 << BIT_L2) and touches & (1 << BIT_B):
                self.arreter("télécommande L2+B")
        except Exception:
            pass

    def _sur_cmd_vue(self, msg):
        """Chaque message vu sur notre topic : s'il ne vient pas de nous (CRC inconnu), quelqu'un d'autre publie."""
        if msg.crc in self._crc_compte:
            return
        self._etrangers += 1
        if self._thread is not None and self._etrangers >= 3:
            self.arreter("un autre programme publie sur %s (code qui contourne le garde, 2e PC ?)" % self.topic)

    # ---------- interne : boucle ----------
    def _compte(self, cle):
        self._compteurs[cle] = self._compteurs.get(cle, 0) + 1

    def _verifs(self, maintenant):
        if maintenant - self._t_etat > 0.1:
            self.arreter("rt/lowstate perdu")
        if self._cmd_equipe is not None and maintenant - self._t_equipe > 0.1:
            self.arreter("le programme de l'équipe ne publie plus (> 0,1 s)")
        if self.duree_max and maintenant - self._t0 > self.duree_max:
            self.arreter("durée max %.0f s atteinte" % self.duree_max)
        e = self._etat
        imu = e.imu_state
        incl = inclinaison(imu)
        if not math.isfinite(incl):
            self.arreter("IMU invalide (NaN)")
        else:
            self._bilan["incl_max_rad"] = max(self._bilan["incl_max_rad"], incl)
            if self.inclinaison_max and incl > self.inclinaison_max:
                r, p = roulis_tangage(imu)
                self.arreter("inclinaison %.2f rad (roulis %.2f, tangage %.2f) : chute ?" % (incl, r, p))
        if self.gyro_max:
            g = max(abs(float(v)) for v in imu.gyroscope)
            if g > self.gyro_max:
                self.arreter("vitesse angulaire du tronc %.1f rad/s > %.1f : chute ou choc ?" % (g, self.gyro_max))
        if self.dq_mesure_max and not self._arret.is_set() and self._cmd_equipe is not None:
            i_max = max(self.indices, key=lambda i: abs(e.motor_state[i].dq))
            if abs(e.motor_state[i_max].dq) > self.dq_mesure_max:
                self._dq_cycles += 1
                if self._dq_cycles >= DQ_MESURE_CYCLES:
                    self.arreter("moteur %d tourne à %.1f rad/s (> %.1f) : emballement ?"
                                 % (i_max, e.motor_state[i_max].dq, self.dq_mesure_max))
            else:
                self._dq_cycles = 0
        for i, t, seuil, nom in self._temperatures(e):
            self._bilan["temp_max"] = max(self._bilan["temp_max"], t)
            if t > seuil:
                self.arreter("moteur %d trop chaud (%s %d °C > %d)" % (i, nom, t, seuil))
        if self.famille == "hg":
            for i in self.indices:
                code = e.motor_state[i].motorstate
                if code and (i, code) not in self._erreurs_vues:
                    self._erreurs_vues.add((i, code))
                    print("[garde] ⚠️ moteur %d signale l'erreur 0x%x (voir fiche : codes motorstate)" % (i, code), flush=True)
        soc = self._lire_soc()
        if soc is not None:
            b = self._bilan
            b["soc_min"] = soc if b["soc_min"] is None else min(b["soc_min"], soc)
            if self.soc_min and soc < self.soc_min - 5:
                self.arreter("batterie à %d %%" % soc)

    def _surveiller_ecart(self, i, q_cmd, q_mes, maintenant):
        e = abs(q_cmd - q_mes)
        self._bilan["ecart_max_rad"] = max(self._bilan["ecart_max_rad"], e)
        if not self.ecart_max or e <= self.ecart_max:
            self._ecart_depuis.pop(i, None)
            return
        t = self._ecart_depuis.setdefault(i, maintenant)
        if maintenant - t > ECART_DUREE:
            self.arreter("moteur %d à %.2f rad de sa consigne depuis %.0f s : bloqué / coincé / consigne inatteignable"
                         % (i, e, ECART_DUREE))

    def _remplir(self, maintenant):
        c, src = self._cmd, self._cmd_equipe
        arret = self._arret.is_set()
        if self.famille == "go":
            c.head[0], c.head[1], c.level_flag, c.gpio = 0xFE, 0xEF, 0xFF, 0
        else:
            c.mode_pr = src["mode_pr"] if src is not None else 0
            c.mode_machine = self._etat.mode_machine
        mesure = [m.q for m in self._etat.motor_state]
        for i, m in enumerate(c.motor_cmd):
            if i not in self._indices_set:
                if not (self.bras and i == 29):
                    m.mode, m.q, m.dq, m.kp, m.kd, m.tau = 0, 0.0, 0.0, 0.0, 0.0, 0.0
                continue
            if arret and not self.bras or src is None:
                m.mode = 1
                m.q, m.dq, m.kp, m.kd, m.tau = (POS_STOP if self.famille == "go" else 0.0), 0.0, 0.0, self.kd_amorti, 0.0
                self._q_pub[i] = mesure[i]
                continue
            mode, q, dq, kp_e, kd_e, tau_e = src[i]
            kp = min(max(kp_e, 0.0), self.kp_max[i])
            kd = min(max(kd_e, 0.0), self.kd_max)
            tau = min(max(tau_e, -self.tau_max), self.tau_max)
            if kp != kp_e: self._compte("kp")
            if kd != kd_e: self._compte("kd")
            if tau != tau_e: self._compte("tau")
            if kd == 0.0 or (self.famille == "go" and dq == VEL_STOP) or not self.dq_max:
                pass
            elif abs(dq) > self.dq_max:
                self._compte("dq")
                dq = math.copysign(self.dq_max, dq)
            m.mode = mode if self.famille == "go" else 1
            if self.bras:
                tau = 0.0
                m.mode = 1
            m.kp, m.kd, m.tau, m.dq = kp, kd, tau, dq
            if kp == 0.0 or abs(q) >= 1e9:
                m.q = q
            else:
                m.q = self._borner_q(i, q, mesure)
                if not arret and (not self.bras or self._poids >= 0.99):
                    self._surveiller_ecart(i, m.q, mesure[i], maintenant)
        if self.bras:
            cible = 0.0 if (arret or src is None) else min(max(src["poids"], 0.0), 1.0)
            pas = DT / 1.0  # poids : 0 -> 1 en 1 s au plus vite
            self._poids += max(-pas, min(pas, cible - self._poids))
            c.motor_cmd[29].q = self._poids
        c.crc = self._crc.Crc(c)

    def _borner_q(self, i, q, mesure):
        lo, hi = self.lim[i]
        qb = min(max(q, lo), hi)
        if qb != q: self._compte("q hors limites")
        if self.vitesse_cible_max:
            pas = self.vitesse_cible_max * DT
            prec = self._q_pub[i] if self._q_pub[i] is not None else mesure[i]
            if abs(qb - prec) > pas:
                self._compte("saut de consigne q")
                qb = prec + math.copysign(pas, qb - prec)
        self._q_pub[i] = qb
        return qb

    def _publier(self, c):
        k = c.crc
        self._crc_compte[k] = self._crc_compte.get(k, 0) + 1
        self._crc_file.append(k)
        if len(self._crc_file) > 1000:
            v = self._crc_file.popleft()
            n = self._crc_compte.get(v, 1) - 1
            if n <= 0:
                self._crc_compte.pop(v, None)
            else:
                self._crc_compte[v] = n
        self._pub.Write(c)

    def _boucle(self):
        suivant = time.monotonic()
        precedent = suivant
        trace_vue = False
        while not self._fin.is_set():
            maintenant = time.monotonic()
            if self._etat is not None and maintenant - self._t0 > 0.5:
                self._bilan["periode_max_ms"] = max(self._bilan["periode_max_ms"], (maintenant - precedent) * 1000)
            precedent = maintenant
            try:
                with self._verrou:
                    self._verifs(maintenant)
                    if self.bras and self._arret.is_set() and self._poids <= 0.0:
                        pass  # bras rendus au contrôleur Unitree : on n'envoie plus rien
                    elif self._cmd_equipe is not None or self._arret.is_set():
                        self._remplir(maintenant)
                        self._publier(self._cmd)
            except Exception as ex:
                if not trace_vue:
                    trace_vue = True
                    traceback.print_exc()
                self.arreter("erreur interne du garde : %r" % ex)
                try:
                    if not self.bras:
                        self._publier(self._cmd_amorti)
                except Exception:
                    pass
            suivant += DT
            attente = suivant - time.monotonic()
            if attente > 0:
                time.sleep(attente)
            else:
                suivant = time.monotonic()
