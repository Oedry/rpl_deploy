"""Téléop : main -> cibles des poignets et des pinces. Ne publie rien ; ne vise que les emplacements TELEOP.

Poignet : consigne = angle de RÉFÉRENCE du poignet robot + rotation relative de la main depuis sa pose neutre.
La référence est la consigne publiée au moment de la capture du neutre (jamais un angle absolu) :
- à la première apparition de la main, et à chaque retour après une perte : référence = consigne publiée,
  neutre = main actuelle -> aucun saut ;
- commande « n » (recentrer) : référence = poignets de la posture (milieu de course),
  neutre = main actuelle ->
  le poignet rejoint le milieu de course à 1 rad/s au plus (borne du pont).
Main perdue : aucune nouvelle cible, le pont tient la dernière.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from g1d_mains.config import Config
from g1d_mains.mapping import (
    FiltreSecondOrdre,
    LisseurPince,
    appliquer_zone_morte,
    fermeture_depuis_ecart,
    q_pince_depuis_fermeture,
    rotation_relative_poignet,
)
from g1d_mains.pont import PontMains
from g1d_mains.slots import COTES, PINCES, POIGNETS
from g1d_mains.sources import SourceMains

AXES = ("roll", "pitch", "yaw")
ORGANES = (*AXES, "pince")


@dataclass(frozen=True)
class Restriction:
    """Ce que l'essai a le droit de bouger. Premier essai au robot : un seul poignet, petite amplitude."""

    cotes: tuple[str, ...] = COTES
    organes: tuple[str, ...] = ORGANES
    echelle: float = 1.0  # multiplie l'amplitude des poignets, dans ]0, 1]

    def __post_init__(self) -> None:
        """Refuse une restriction incohérente."""
        if not set(self.cotes) <= set(COTES) or not self.cotes:
            raise ValueError(f"côtés permis : {COTES}, reçu {self.cotes}")
        if not set(self.organes) <= set(ORGANES) or not self.organes:
            raise ValueError(f"organes permis : {ORGANES}, reçu {self.organes}")
        if not 0.0 < self.echelle <= 1.0:
            raise ValueError(f"échelle d'amplitude dans ]0, 1], reçu {self.echelle}")


class _Main:
    def __init__(self, cfg: Config) -> None:
        p = cfg["poignets"]
        self.r_neutre: np.ndarray | None = None
        self.ref = np.zeros(3)
        self.brut = np.zeros(3)
        self.filtre = FiltreSecondOrdre(float(p["filtre_omega"]), float(p["filtre_zeta"]))
        self.lisseur = LisseurPince(float(cfg["pince"]["lissage"]), float(cfg["pince"]["zone_morte"]))
        self.ouvert_m = float(cfg["pince"]["ecart_ouvert_m"])
        self.ferme_m = float(cfg["pince"]["ecart_ferme_m"])
        self.visible = False
        self.recentrer = False
        self.dernier_ecart: float | None = None


class TeleopMains:
    """Un tour de `pas` par cycle de téléop (~100 Hz)."""

    def __init__(
        self,
        source: SourceMains,
        pont: PontMains,
        cfg: Config,
        journal: Callable[[str], None] = print,
        restriction: Restriction | None = None,
    ):
        """`cfg` fournit gains, filtre, calibration de pince et posture ; `restriction` limite l'essai."""
        self.source = source
        self.pont = pont
        self.journal = journal
        p = cfg["poignets"]
        self.gain = [float(x) for x in p["gain"]]
        self.signe = [float(x) for x in p["signe"]]
        self.restriction = restriction or Restriction()
        self.amplitude = [float(x) * self.restriction.echelle for x in p["amplitude_rad"]]
        self.zone_morte = float(p["zone_morte_rad"])
        self.perime_s = float(cfg["leap"]["perime_s"])
        self.gamma = float(cfg["pince"]["gamma"])
        self.gain_pince = float(cfg["pince"]["gain"])
        self.q_ouverte = float(cfg["pince"]["q_ouverte_rad"])
        self.poignets_posture = np.array([float(x) for x in cfg["posture"]["poignets"]])
        self.mains = {c: _Main(cfg) for c in COTES}
        self._calibration: tuple[str, float] | None = None

    # ------------------------------------------------------------------------------------------- commandes

    def recentrer(self) -> None:
        """Au prochain échantillon : poignets vers le milieu de course, main actuelle = neutre."""
        for m in self.mains.values():
            m.recentrer = True
        self.journal("[TELEOP] recentrage : gardez les mains à plat, immobiles")

    def calibrer(self, mode: str, delai_s: float = 3.0) -> None:
        """Lance un compte à rebours avant de capturer l'écart pouce-doigts 'ouvert' ou 'ferme'."""
        if mode not in ("ouvert", "ferme"):
            raise ValueError(mode)
        self._calibration = (mode, time.monotonic() + delai_s)
        self.journal(f"[TELEOP] calibration pince {mode} dans {delai_s:.0f} s : tenez la pose")

    def _finir_calibration(self) -> None:
        if self._calibration is None or time.monotonic() < self._calibration[1]:
            return
        mode = self._calibration[0]
        self._calibration = None
        for cote, m in self.mains.items():
            if m.dernier_ecart is None or not m.visible:
                self.journal(f"[TELEOP] calibration {mode} {cote} : main non vue, inchangée")
                continue
            if mode == "ouvert":
                m.ouvert_m = max(m.dernier_ecart - 0.004, m.ferme_m + 0.025)
            else:
                m.ferme_m = min(m.ouvert_m - 0.025, m.dernier_ecart + 0.003)
            self.journal(
                f"[TELEOP] pince {cote} : ouvert={m.ouvert_m * 100:.1f} cm fermé={m.ferme_m * 100:.1f} cm"
            )

    # ------------------------------------------------------------------------------------------- cycle

    def pas(self, dt: float) -> None:
        """Lit les deux mains et pose les cibles des poignets et des pinces."""
        publie = None
        for cote, m in self.mains.items():
            if cote not in self.restriction.cotes:
                continue
            e = self.source.echantillon(cote, self.perime_s)
            if e is None:
                if m.visible:
                    m.visible = False
                    self.journal(f"[TELEOP] main {cote} PERDUE : poignet et pince tenus")
                continue
            if publie is None:
                publie = self.pont.pose_publiee()
            if not m.visible or m.r_neutre is None or m.recentrer:
                m.r_neutre = e.r_main.copy()
                if m.recentrer:
                    m.ref = self.poignets_posture.copy()
                    m.recentrer = False
                else:
                    m.ref = np.array([publie[i] for i in POIGNETS[cote]])
                m.filtre.remettre()
                m.brut = np.zeros(3)
                self.journal(
                    f"[TELEOP] main {cote} VUE : neutre capté, référence poignet "
                    f"{np.round(m.ref, 3).tolist()}"
                )
                m.visible = True
            rel = rotation_relative_poignet(m.r_neutre, e.r_main, self.gain, self.signe, self.amplitude)
            m.brut = appliquer_zone_morte(m.brut, rel, self.zone_morte)
            lisse = m.filtre.pas(m.brut, dt)
            for k, i in enumerate(POIGNETS[cote]):
                if AXES[k] in self.restriction.organes:
                    self.pont.viser(i, float(m.ref[k] + lisse[k]))
            if e.ecart_m is not None and "pince" in self.restriction.organes:
                m.dernier_ecart = e.ecart_m
                c = fermeture_depuis_ecart(e.ecart_m, m.ouvert_m, m.ferme_m, self.gamma, self.gain_pince)
                self.pont.viser(PINCES[cote], q_pince_depuis_fermeture(m.lisseur.maj(c), self.q_ouverte))
        self._finir_calibration()
