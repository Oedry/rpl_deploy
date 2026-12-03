"""Pont mains -> G1-D : un seul fil publie `rt/lowcmd` à cadence fixe ; la téléop pose des cibles.

Le pont est le seul écrivain de tous les moteurs. Il :
- s'arme sur la pose MESURÉE (`rt/lowstate`) : les 35 emplacements, `mode_machine`, gains par classe, CRC ;
- ne publie rien sans `envoyer=True` (dry-run par défaut) ;
- fait avancer chaque consigne publiée vers sa cible à vitesse bornée, et la garde près de la mesure ;
- tient la dernière consigne si `rt/lowstate` se tait ;
- signale le plus grand écart entre deux publications.
Le transport (DDS réel, DDS simulé, MuJoCo en mémoire) est interchangeable : voir `transport_dds.py` et
`sim_mujoco.py`.
"""

from __future__ import annotations

import math
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any, Protocol

from g1d_mains.config import Config
from g1d_mains.mapping import AntiSerrage, pas_limite
from g1d_mains.messages import EtatBas
from g1d_mains.slots import LIBRES, PILOTES, PINCES, POSTURE, TABLE, TELEOP, Role, borner

TOLERANCE_REFUS_RAD = 0.3  # mesure hors bornes de plus que cela à l'armement : refus


class Transport(Protocol):
    """Ce que le pont attend d'un transport."""

    nom: str

    def demarrer(self, sur_etat: Callable[[EtatBas], None]) -> None:
        """Commence à recevoir `rt/lowstate` ; `sur_etat` est appelé à chaque message."""

    def nouvelle_commande(self) -> Any:
        """Rend un message vierge aux champs de LowCmd_."""

    def signer(self, cmd: Any) -> None:
        """Pose le CRC."""

    def publier(self, cmd: Any) -> None:
        """Envoie le message sur `rt/lowcmd`."""

    def fermer(self) -> None:
        """Libère les ressources."""


class PontMains:
    """Publie à cadence fixe ; `viser` pose des cibles, jamais de publication directe."""

    def __init__(
        self, transport: Transport, cfg: Config, envoyer: bool, journal: Callable[[str], None] = print
    ):
        """Branche le transport ; rien n'est publié avant `demarrer`, et jamais sans `envoyer`."""
        self.transport = transport
        self.envoyer = envoyer
        self.journal = journal
        self.periode_s = 1.0 / float(cfg["publication"]["frequence_hz"])
        self.lowstate_perime_s = float(cfg["publication"]["lowstate_perime_s"])
        self.alerte_ecart_s = float(cfg["publication"]["alerte_ecart_s"])
        self.temperature_alerte_c = float(cfg["pince"]["temperature_alerte_c"])
        self.vitesse = {i: TABLE[i].vitesse_max for i in PILOTES}
        for i in POSTURE:
            self.vitesse[i] = float(cfg["posture"]["vitesse_bras_rad_s"])
        self.anti_serrage = {
            i: AntiSerrage(
                float(cfg["pince"]["serrage_seuil_rad"]),
                float(cfg["pince"]["serrage_duree_max_s"]),
                float(cfg["pince"]["serrage_relache_rad"]),
                float(cfg["pince"]["temperature_coupure_c"]),
            )
            for i in PINCES.values()
        }
        self.horloge = time.monotonic  # remplaçable dans les tests
        self.pire_ecart_s = 0.0
        self.n_publications = 0
        self.n_erreurs = 0
        self._verrou = threading.Lock()
        self._etat: EtatBas | None = None
        self._cibles: dict[int, float] = {}
        self._publie: dict[int, float] = {}
        self._depart: dict[int, float] = {}
        self._arret = threading.Event()
        self._fil: threading.Thread | None = None
        self._msg: Any = None
        self._perime = False
        self._etats_pince: dict[int, str] = {i: "libre" for i in PINCES.values()}
        self._alerte_temperature: set[int] = set()
        self._dernier_rapport = 0.0
        self._t_dernier_pas: float | None = None

    # ------------------------------------------------------------------------------------ réception

    def _sur_etat(self, etat: EtatBas) -> None:
        with self._verrou:
            self._etat = etat

    def etat(self) -> EtatBas | None:
        """Dernier `rt/lowstate` reçu."""
        with self._verrou:
            return self._etat

    # ----------------------------------------------------------------------------------------------- armement

    def armer(self, delai_s: float = 3.0) -> dict[int, float]:
        """Attend `rt/lowstate` puis prépare le message sur la pose MESURÉE. Rend cette pose de départ."""
        self.transport.demarrer(self._sur_etat)
        fin = time.monotonic() + delai_s
        while self.etat() is None:
            if time.monotonic() > fin:
                raise RuntimeError(
                    f"rt/lowstate muet après {delai_s:.0f} s ({self.transport.nom}) : vérifier l'interface "
                    "réseau et le domaine DDS ; rien n'a été publié"
                )
            time.sleep(0.01)
        etat = self.etat()
        assert etat is not None
        problemes = []
        for i in PILOTES:
            q = etat.q[i]
            e = TABLE[i]
            if not math.isfinite(q):
                problemes.append(f"{e.articulation} (emplacement {i}) : mesure non finie")
            elif q < e.borne_basse - TOLERANCE_REFUS_RAD or q > e.borne_haute + TOLERANCE_REFUS_RAD:
                problemes.append(
                    f"{e.articulation} (emplacement {i}) : mesure {q:+.3f} rad hors de "
                    f"[{e.borne_basse:+.2f}, {e.borne_haute:+.2f}]"
                )
        if problemes:
            raise RuntimeError("armement refusé, rien n'a été publié :\n  - " + "\n  - ".join(problemes))
        msg = self.transport.nouvelle_commande()
        msg.mode_pr = 0
        msg.mode_machine = etat.mode_machine
        for i in range(len(msg.motor_cmd)):
            m = msg.motor_cmd[i]
            m.q, m.dq, m.tau = float(etat.q[i]), 0.0, 0.0
            if i in TABLE:
                m.mode, m.kp, m.kd = 1, TABLE[i].kp, TABLE[i].kd
            else:
                m.mode, m.kp, m.kd = 0, 0.0, 0.0
        with self._verrou:
            self._msg = msg
            self._publie = {i: float(etat.q[i]) for i in PILOTES}
            self._cibles = dict(self._publie)
            self._depart = dict(self._publie)
        libres = ", ".join(str(i) for i in LIBRES)
        self.journal(
            f"[PONT] armé sur la pose mesurée ; mode_machine={etat.mode_machine} ; "
            f"emplacements en mode 0 : {libres}"
        )
        self.journal(
            f"[PONT] taille mesurée (à vérifier : tronc droit) : lacet[12]={etat.q[12]:+.3f} "
            f"[13]={etat.q[13]:+.3f} [14]={etat.q[14]:+.3f} rad ; le tangage n'est pas piloté ici"
        )
        return dict(self._depart)

    # ----------------------------------------------------------------------------------------------- cibles

    def viser(self, i: int, q: float) -> None:
        """Pose une cible bornée pour un poignet ou une pince (seuls emplacements de la téléop)."""
        if i not in TELEOP:
            raise ValueError(f"emplacement {i} : la téléop ne pilote que les poignets et les pinces {TELEOP}")
        self._poser(i, q)

    def viser_pose(self, pose: dict[int, float]) -> None:
        """Pose des cibles de posture ou de retour (bras, poignets, pinces). Le lacet de taille reste tenu."""
        for i, q in pose.items():
            if TABLE[i].role is Role.TENU:
                raise ValueError(
                    f"emplacement {i} ({TABLE[i].articulation}) : tenu sur sa mesure, non pilotable"
                )
            self._poser(i, q)

    def _poser(self, i: int, q: float) -> None:
        if not math.isfinite(q):
            self.n_erreurs += 1
            self.journal(f"[PONT] cible non finie ignorée pour {TABLE[i].articulation}")
            return
        with self._verrou:
            self._cibles[i] = borner(i, q)

    def pose_publiee(self) -> dict[int, float]:
        """Dernières consignes publiées des emplacements pilotés."""
        with self._verrou:
            return dict(self._publie)

    def cibles(self) -> dict[int, float]:
        """Cibles courantes des emplacements pilotés."""
        with self._verrou:
            return dict(self._cibles)

    def attendre(self, pose: dict[int, float], tolerance: float = 0.01, delai_s: float = 30.0) -> bool:
        """Attend que les consignes publiées aient rejoint `pose` (bornée). Rend False au-delà du délai."""
        but = {i: borner(i, q) for i, q in pose.items()}
        fin = time.monotonic() + delai_s
        while time.monotonic() < fin:
            if self._fil is not None and not self._fil.is_alive():
                return False
            publie = self.pose_publiee()
            if all(abs(publie[i] - q) <= tolerance for i, q in but.items()):
                return True
            time.sleep(0.02)
        return False

    # ---------------------------------------------------------------------------------- publication

    def demarrer(self) -> None:
        """Lance le fil de publication (il tient d'abord la pose mesurée)."""
        if self._msg is None:
            raise RuntimeError("armer() d'abord")
        self._fil = threading.Thread(target=self.boucle, name="pont-lowcmd", daemon=True)
        self._fil.start()

    def vivant(self) -> bool:
        """Le fil de publication tourne-t-il ?"""
        return self._fil is not None and self._fil.is_alive()

    def arreter(self) -> None:
        """Arrête le fil de publication (à n'appeler qu'une fois revenu à la pose de départ)."""
        self._arret.set()
        if self._fil is not None:
            self._fil.join(timeout=1.0)

    def boucle(self) -> None:
        """Le fil de publication : il ne fait rien d'autre."""
        prochain = dernier = time.monotonic()
        while not self._arret.is_set():
            try:
                self.cycle()
            except Exception:  # noqa: BLE001 - le fil ne doit jamais mourir en silence : on écrit, on continue
                self.n_erreurs += 1
                if self.n_erreurs == 1 or self.n_erreurs % 250 == 0:
                    self.journal(
                        f"[PONT] ERREUR n°{self.n_erreurs} dans la boucle de publication :\n"
                        f"{traceback.format_exc()}"
                    )
            maintenant = time.monotonic()
            ecart = maintenant - dernier
            if ecart > self.alerte_ecart_s and self.n_publications > 1:
                self.journal(f"[PONT] écart de {ecart * 1000:.0f} ms entre deux publications")
            self.pire_ecart_s = max(self.pire_ecart_s, ecart)
            dernier = maintenant
            prochain += self.periode_s
            attente = prochain - time.monotonic()
            if attente < -self.periode_s:  # en retard d'un cycle : on ne rattrape pas en rafale
                prochain = time.monotonic()
                attente = 0.0
            time.sleep(max(0.0, attente))

    def cycle(self) -> None:
        """Un cycle de publication : consignes, CRC, puis envoi (seulement avec `envoyer`)."""
        self.un_pas()
        self.transport.signer(self._msg)
        if self.envoyer:
            self.transport.publier(self._msg)
        self.n_publications += 1

    def un_pas(self) -> None:
        """Avance d'une période toutes les consignes publiées (appelé par la boucle et les tests)."""
        maintenant = self.horloge()
        # Pas réel depuis le précédent, plafonné à une période : un rattrapage en rafale
        # n'accélère pas le robot.
        dt = (
            self.periode_s
            if self._t_dernier_pas is None
            else min(maintenant - self._t_dernier_pas, self.periode_s)
        )
        self._t_dernier_pas = maintenant
        with self._verrou:
            etat = self._etat
            perime = etat is None or (maintenant - etat.t) > self.lowstate_perime_s
            if perime != self._perime:
                self._perime = perime
                quoi = "muet : on tient la dernière consigne" if perime else "revenu"
                self.journal(f"[PONT] rt/lowstate {quoi}")
            for i in TELEOP + POSTURE:
                cible = self._publie[i] if perime else self._cibles[i]
                q = pas_limite(self._publie[i], cible, self.vitesse[i], dt)
                if self.envoyer and not perime:
                    assert etat is not None
                    q = self._contraindre_a_la_mesure(i, q, etat, dt)
                if math.isfinite(q):
                    self._publie[i] = q
                    self._msg.motor_cmd[i].q = q
        self._rapport(maintenant)

    def _contraindre_a_la_mesure(self, i: int, q: float, etat: EtatBas, dt: float) -> float:
        mesure = etat.q[i]
        ecart = TABLE[i].ecart_mesure_max
        if ecart is not None:
            q = min(max(q, mesure - ecart), mesure + ecart)
        if i in self.anti_serrage:
            a = self.anti_serrage[i]
            q = a.corriger(q, mesure, etat.temperature[i], dt)
            if a.etat != self._etats_pince[i]:
                self._etats_pince[i] = a.etat
                self.journal(f"[PONT] pince {TABLE[i].articulation} : {a.etat}")
            if etat.temperature[i] >= self.temperature_alerte_c and i not in self._alerte_temperature:
                self._alerte_temperature.add(i)
                self.journal(
                    f"[PONT] ATTENTION pince {TABLE[i].articulation} à {etat.temperature[i]:.0f} °C : "
                    "ouvrez-la"
                )
            elif etat.temperature[i] < self.temperature_alerte_c - 5.0:
                self._alerte_temperature.discard(i)
        return q

    def _rapport(self, maintenant: float) -> None:
        if maintenant - self._dernier_rapport < 2.0:
            return
        self._dernier_rapport = maintenant
        publie = self.pose_publiee()
        etat = self.etat()
        morceaux = []
        for i in TELEOP:
            nom = TABLE[i].articulation.replace("_joint", "")
            m = f"/{etat.q[i]:+.2f}" if (etat is not None and self.envoyer) else ""
            morceaux.append(f"{nom}={publie[i]:+.2f}{m}")
        temp = ""
        if etat is not None:
            temp = " | T pinces " + "/".join(f"{etat.temperature[i]:.0f}" for i in PINCES.values()) + " °C"
        mode = "ENVOI" if self.envoyer else "DRY-RUN (rien n'est publié)"
        self.journal(
            f"[PONT] {mode} | pire écart {self.pire_ecart_s * 1000:.0f} ms{temp} | consigne/mesure : "
            + " ".join(morceaux)
        )
