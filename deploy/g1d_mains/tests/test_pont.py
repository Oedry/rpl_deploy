"""Pont : armement sur la mesure, dry-run, propriétaires, vitesses, pannes."""

from __future__ import annotations

import time

import pytest

from g1d_mains.pont import PontMains
from g1d_mains.slots import LIBRES, PILOTES, PINCES, POIGNETS, POSTURE, TABLE, TELEOP
from g1d_mains.tests.conftest import FauxTransport

# Toutes les mesures différentes de 0 : un départ « à 0 rad » se verrait sur chaque emplacement.
MESURE = {i: 0.01 * (i + 1) for i in range(35)} | {31: 2.0, 33: 4.0, 18: 1.4, 25: 1.4}


class Horloge:
    """Horloge simulée : chaque pas de pont dure exactement une période."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _pont(cfg, envoyer=True, q=MESURE):
    t = FauxTransport(q_initial=q)
    p = PontMains(t, cfg, envoyer=envoyer, journal=lambda _m: None)
    depart = p.armer(delai_s=0.2)
    p.horloge = Horloge()
    return t, p, depart


def _pas(t, p, n, q=None):
    for _ in range(n):
        p.horloge.t += p.periode_s
        t.donner_etat(q if q is not None else MESURE, t=p.horloge.t)
        p.cycle()


def test_robot_muet_rien_publie(cfg):
    t = FauxTransport(q_initial=None)
    p = PontMains(t, cfg, envoyer=True, journal=lambda _m: None)
    with pytest.raises(RuntimeError, match="rien n'a été publié"):
        p.armer(delai_s=0.05)
    assert t.publies == []


def test_mesure_hors_bornes_refusee(cfg):
    with pytest.raises(RuntimeError, match="armement refusé"):
        _pont(cfg, q=MESURE | {20: 2.5})


def test_premier_message_recopie_la_mesure(cfg):
    t, p, depart = _pont(cfg)
    _pas(t, p, 1)
    msg = t.publies[0]
    assert msg.mode_machine == 5 and msg.mode_pr == 0
    for i in range(35):
        assert msg.motor_cmd[i].q == pytest.approx(MESURE[i])
        assert msg.motor_cmd[i].dq == 0.0 and msg.motor_cmd[i].tau == 0.0
    assert depart == pytest.approx({i: MESURE[i] for i in PILOTES})


def test_gains_et_modes_par_classe(cfg):
    _, p, _ = _pont(cfg)
    m = p._msg.motor_cmd
    for i in LIBRES:
        assert (m[i].mode, m[i].kp, m[i].kd) == (0, 0.0, 0.0)
    for i in (31, 33):
        assert (m[i].mode, m[i].kp, m[i].kd) == (1, 5.0, 0.05)
    for i in (*POIGNETS["left"], *POIGNETS["right"]):
        assert (m[i].mode, m[i].kp, m[i].kd) == (1, 40.0, 1.5)
    for i in POSTURE:
        assert (m[i].mode, m[i].kp, m[i].kd) == (1, 80.0, 3.0)
    assert set(range(12)) <= set(LIBRES) and {13, 14, 29, 30, 32, 34} <= set(LIBRES)


def test_dry_run_ne_publie_rien(cfg):
    t, p, _ = _pont(cfg, envoyer=False)
    p.horloge = time.monotonic
    p.viser(19, 0.8)
    t.donner_etat(MESURE)
    p.demarrer()  # le vrai fil de publication
    time.sleep(0.1)
    p.arreter()
    assert t.publies == [] and t.signes > 10
    assert p.pose_publiee()[19] > MESURE[19]  # le calcul tourne quand même


def test_un_seul_proprietaire(cfg):
    _, p, _ = _pont(cfg)
    for i in (*POSTURE, 12, 0, 13, 29, 32):
        with pytest.raises(ValueError):
            p.viser(i, 0.0)
    with pytest.raises(ValueError):
        p.viser_pose({12: 0.3})


def test_cibles_bornees(cfg):
    _, p, _ = _pont(cfg)
    p.viser(31, 6.0)
    p.viser(19, -5.0)
    p.viser(20, float("nan"))
    c = p.cibles()
    assert c[31] == pytest.approx(5.2) and c[19] == pytest.approx(TABLE[19].borne_basse)
    assert c[20] == pytest.approx(MESURE[20])


def test_vitesse_poignet_bornee_a_1_rad_s(cfg):
    t, p, _ = _pont(cfg, envoyer=False)
    p.viser(19, MESURE[19] + 1.0)
    _pas(t, p, 125)  # 0,5 s
    assert p.pose_publiee()[19] - MESURE[19] == pytest.approx(0.5, abs=1e-6)


def test_vitesse_bras_bornee_par_la_posture(cfg):
    t, p, _ = _pont(cfg, envoyer=False)
    p.viser_pose({18: 0.0})
    _pas(t, p, 250)  # 1 s à 0,3 rad/s
    assert MESURE[18] - p.pose_publiee()[18] == pytest.approx(0.3, abs=1e-6)


def test_consigne_gardee_pres_de_la_mesure(cfg):
    t, p, _ = _pont(cfg, envoyer=True)
    p.viser(31, 0.0)  # fermer
    _pas(t, p, 500)  # la mesure ne bouge pas (objet dans la pince)
    assert p.pose_publiee()[31] == pytest.approx(MESURE[31] - 0.18)


def test_lowstate_muet_on_tient(cfg):
    t, p, _ = _pont(cfg, envoyer=True)
    p.viser(19, 1.0)
    t.donner_etat(MESURE, t=p.horloge.t - 10.0)  # dernier état vieux de 10 s
    avant = p.pose_publiee()[19]
    for _ in range(100):
        p.horloge.t += p.periode_s
        p.un_pas()
    assert p.pose_publiee()[19] == avant


def test_rafale_n_accelere_pas(cfg):
    t, p, _ = _pont(cfg, envoyer=False)
    p.viser(19, MESURE[19] + 1.0)
    _pas(t, p, 10)
    for _ in range(50):  # 50 pas sans que le temps avance (rattrapage en rafale)
        p.un_pas()
    assert p.pose_publiee()[19] - MESURE[19] == pytest.approx(10 * p.periode_s, abs=1e-9)


def test_la_boucle_survit_a_une_erreur(cfg):
    t, p, _ = _pont(cfg, envoyer=True)
    p.horloge = time.monotonic
    appels = {"n": 0}
    publier = t.publier

    def publier_capricieux(cmd):
        appels["n"] += 1
        if appels["n"] == 3:
            raise OSError("réseau")
        publier(cmd)

    t.publier = publier_capricieux
    t.donner_etat(MESURE)
    p.demarrer()
    time.sleep(0.1)
    p.arreter()
    assert p.n_erreurs == 1 and len(t.publies) >= 10


def test_teleop_ne_concerne_que_poignets_et_pinces():
    assert set(TELEOP) == {19, 20, 21, 26, 27, 28, 31, 33}
    assert PINCES == {"left": 31, "right": 33}
