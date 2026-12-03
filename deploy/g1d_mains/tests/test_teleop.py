"""Téléop : poignet relatif à la référence publiée, perte et retour de la main, pince."""

from __future__ import annotations

import math

import numpy as np
import pytest

from g1d_mains.pont import PontMains
from g1d_mains.slots import PILOTES
from g1d_mains.sources import Echantillon
from g1d_mains.teleop import Restriction, TeleopMains
from g1d_mains.tests.conftest import FauxTransport

MESURE = {i: 0.0 for i in PILOTES} | {19: 0.7, 20: -0.2, 21: 0.1, 31: 2.0, 33: 2.0}


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class FausseSource:
    def __init__(self):
        self.r = {"left": np.eye(3), "right": np.eye(3)}
        self.ecart = {"left": 0.12, "right": 0.12}
        self.vue = {"left": True, "right": True}

    def echantillon(self, cote, perime_s):
        if not self.vue[cote]:
            return None
        return Echantillon(self.r[cote].copy(), self.ecart[cote], 0.0)

    def fermer(self):
        pass


@pytest.fixture
def montage(cfg):
    t = FauxTransport(q_initial=MESURE)
    p = PontMains(t, cfg, envoyer=False, journal=lambda _m: None)
    p.armer(delai_s=0.2)
    s = FausseSource()
    return s, p, TeleopMains(s, p, cfg, journal=lambda _m: None)


def _tourner(teleop, n=200):
    for _ in range(n):
        teleop.pas(0.01)


def test_main_au_neutre_ne_ramene_pas_le_poignet_a_zero(montage):
    s, p, teleop = montage
    _tourner(teleop)
    assert p.cibles()[19] == pytest.approx(0.7)  # référence = consigne publiée, pas 0 rad absolu
    assert p.cibles()[20] == pytest.approx(-0.2)


def test_rotation_relative_ajoutee_a_la_reference(montage):
    s, p, teleop = montage
    _tourner(teleop, 5)
    s.r["left"] = _rx(0.3)
    _tourner(teleop, 300)
    assert p.cibles()[19] == pytest.approx(0.7 + 0.9 * 0.3, abs=2e-3)


def test_main_perdue_tenue_puis_reprise_sans_saut(montage):
    s, p, teleop = montage
    _tourner(teleop, 5)
    s.r["left"] = _rx(0.3)
    _tourner(teleop, 300)
    tenue = p.cibles()[19]
    s.vue["left"] = False
    s.r["left"] = _rx(-0.6)  # la main revient tournée ailleurs
    _tourner(teleop, 50)
    assert p.cibles()[19] == tenue
    s.vue["left"] = True
    _tourner(teleop, 1)
    publie = p.pose_publiee()[19]
    assert abs(p.cibles()[19] - publie) < 1e-6  # neutre recapté : la cible part de la consigne publiée


def test_recentrer_vise_le_milieu_de_course(montage):
    s, p, teleop = montage
    _tourner(teleop, 5)
    teleop.recentrer()
    _tourner(teleop, 5)
    assert p.cibles()[19] == pytest.approx(0.0)


def test_pince_main_ouverte_puis_fermee(montage):
    s, p, teleop = montage
    _tourner(teleop, 50)
    assert p.cibles()[31] == pytest.approx(5.2)
    s.ecart["left"] = 0.02
    _tourner(teleop, 50)
    assert p.cibles()[31] == pytest.approx(0.0, abs=1e-3)


def test_restriction_un_seul_poignet_un_seul_axe(cfg):
    t = FauxTransport(q_initial=MESURE)
    p = PontMains(t, cfg, envoyer=False, journal=lambda _m: None)
    p.armer(delai_s=0.2)
    s = FausseSource()
    teleop = TeleopMains(
        s,
        p,
        cfg,
        journal=lambda _m: None,
        restriction=Restriction(cotes=("left",), organes=("roll",), echelle=0.3),
    )
    _tourner(teleop, 5)
    s.r["left"] = _rx(2.0) @ np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    s.r["right"] = _rx(0.5)
    s.ecart = {"left": 0.02, "right": 0.02}
    _tourner(teleop, 300)
    c = p.cibles()
    assert c[19] == pytest.approx(0.7 + 0.85 * 0.3, abs=2e-3)  # amplitude réduite à 30 %
    assert c[31] == MESURE[31] and c[33] == MESURE[33]  # pinces non pilotées
    assert c[26] == MESURE[26] and c[20] == MESURE[20]  # poignet droit et autres axes : tenus


def test_restriction_incoherente_refusee():
    for kw in ({"cotes": ("milieu",)}, {"organes": ()}, {"echelle": 1.5}, {"echelle": 0.0}):
        with pytest.raises(ValueError):
            Restriction(**kw)
