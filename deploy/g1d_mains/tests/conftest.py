"""Outils communs des tests : chemin d'import et faux transport."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[2]
if str(DEPLOY) not in sys.path:
    sys.path.insert(0, str(DEPLOY))

from g1d_mains.config import charger  # noqa: E402
from g1d_mains.messages import CommandeBasse, EtatBas, copier_commande  # noqa: E402
from g1d_mains.slots import N_EMPLACEMENTS  # noqa: E402


class FauxTransport:
    """Transport en mémoire : garde les messages publiés, fournit l'état qu'on lui donne."""

    nom = "faux"

    def __init__(self, q_initial: dict[int, float] | None = None) -> None:
        """`q_initial` : état émis dès l'abonnement (None : robot muet)."""
        self.q_initial = q_initial
        self.rappel = None
        self.publies: list[CommandeBasse] = []
        self.signes = 0

    def demarrer(self, sur_etat):
        """Garde le rappel ; émet l'état initial s'il y en a un."""
        self.rappel = sur_etat
        if self.q_initial is not None:
            self.donner_etat(self.q_initial)

    def donner_etat(
        self, q: dict[int, float] | None = None, temperature: float = 30.0, t: float | None = None
    ):
        """Émet un `rt/lowstate` (0 partout sauf `q`)."""
        valeurs = [0.0] * N_EMPLACEMENTS
        for i, v in (q or {}).items():
            valeurs[i] = v
        etat = EtatBas(
            mode_machine=5,
            q=tuple(valeurs),
            dq=tuple([0.0] * N_EMPLACEMENTS),
            temperature=tuple([temperature] * N_EMPLACEMENTS),
            motorstate=tuple([0] * N_EMPLACEMENTS),
            t=time.monotonic() if t is None else t,
        )
        self.rappel(etat)
        return etat

    def nouvelle_commande(self):
        """Message vierge."""
        return CommandeBasse()

    def signer(self, cmd):
        """Compte les signatures."""
        self.signes += 1
        cmd.crc = 1234

    def publier(self, cmd):
        """Garde une copie."""
        self.publies.append(copier_commande(cmd))

    def fermer(self):
        """Rien."""


@pytest.fixture
def cfg():
    """Configuration par défaut du dépôt."""
    return charger()
