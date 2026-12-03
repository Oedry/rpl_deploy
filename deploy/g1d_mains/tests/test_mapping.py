"""Fonctions pures : pince, orientation, filtres, limiteurs."""

from __future__ import annotations

import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import pytest

from g1d_mains import mapping as mp
from g1d_mains.slots import Q_PINCE_OUVERTE_MAX
from g1d_mains.tests.conftest import DEPLOY


def test_pince_0_est_fermee_et_5_2_ouverte():
    assert mp.q_pince_depuis_fermeture(1.0) == 0.0
    assert mp.q_pince_depuis_fermeture(0.0) == pytest.approx(5.2)
    assert mp.q_pince_depuis_fermeture(0.5) == pytest.approx(2.6)


def test_pince_ne_depasse_jamais_5_2():
    for c in (-3.0, -0.1, 0.0, 0.3, 1.0, 7.0):
        assert 0.0 <= mp.q_pince_depuis_fermeture(c) <= Q_PINCE_OUVERTE_MAX
    with pytest.raises(ValueError):
        mp.q_pince_depuis_fermeture(0.0, q_ouverte=5.35)


def test_main_ouverte_ouvre_la_pince():
    ouverte = mp.fermeture_depuis_ecart(0.12, 0.115, 0.024, 0.9, 1.08)
    fermee = mp.fermeture_depuis_ecart(0.02, 0.115, 0.024, 0.9, 1.08)
    assert ouverte == 0.0 and fermee == 1.0
    assert mp.q_pince_depuis_fermeture(ouverte) > mp.q_pince_depuis_fermeture(fermee)


def test_calibration_incoherente_refusee():
    with pytest.raises(ValueError):
        mp.fermeture_depuis_ecart(0.05, 0.03, 0.03, 0.9, 1.0)


def test_ecart_pouce_doigts():
    bouts = [(0, 0, 0), (0.1, 0, 0), (0.05, 0, 0), (0.1, 0, 0), (0.1, 0, 0)]
    assert mp.ecart_pouce_doigts(bouts) == pytest.approx(0.75 * 0.05 + 0.25 * 0.0875)
    assert mp.ecart_pouce_doigts([(0, 0, 0)]) is None


def test_conversion_machoire_aller_retour():
    assert mp.machoire_depuis_q_pince(0.0) == 0.0
    assert mp.machoire_depuis_q_pince(5.4) == pytest.approx(0.041)
    assert mp.q_pince_depuis_machoire(mp.machoire_depuis_q_pince(2.0)) == pytest.approx(2.0)


def test_lisseur_pince():
    lisseur = mp.LisseurPince(0.5, 0.01)
    assert lisseur.maj(0.4) == 0.4
    assert lisseur.maj(0.405) == 0.4  # zone morte
    assert lisseur.maj(1.0) == pytest.approx(0.7)


def _rot(axe, a):
    c, s = math.cos(a), math.sin(a)
    return [
        np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    ][axe]


def test_angles_xyz_retrouve_roll_pitch_yaw():
    r = _rot(0, 0.3) @ _rot(1, -0.4) @ _rot(2, 0.5)
    assert mp.angles_xyz(r) == pytest.approx((0.3, -0.4, 0.5))


def test_rotation_relative_depuis_neutre_quelconque_et_bornee():
    neutre = _rot(2, 1.0) @ _rot(0, -0.7)
    main = neutre @ _rot(0, 0.2) @ _rot(1, 0.1) @ _rot(2, -0.3)
    rel = mp.rotation_relative_poignet(neutre, main, [1, 1, 1], [1, 1, 1], [1, 1, 1])
    assert rel == pytest.approx([0.2, 0.1, -0.3])
    rel = mp.rotation_relative_poignet(
        neutre, neutre @ _rot(0, 1.4), [1, 1, 1], [-1, 1, 1], [0.85, 0.75, 0.75]
    )
    assert rel[0] == pytest.approx(-0.85)


def _quat(r):
    w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    return ((r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w), w)


def test_matrice_main_identique_au_code_d_origine():
    spec = importlib.util.spec_from_file_location("math_tools", DEPLOY / "deploy_mujoco/utils/math_tools.py")
    origine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(origine)
    q = _quat(_rot(0, 0.3) @ _rot(1, 0.5) @ _rot(2, -0.2))
    for cote in ("left", "right"):
        attendu = origine.quat_to_robot_hand_matrix(SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3]), cote)
        assert mp.matrice_main_robot(q, cote) == pytest.approx(attendu)


def test_quaternion_nul_refuse():
    with pytest.raises(ValueError):
        mp.matrice_main_robot((0, 0, 0, 0), "left")


def test_filtre_sans_depassement_et_converge():
    f = mp.FiltreSecondOrdre(14.0, 1.05)
    sorties = [f.pas([0.5, -0.5, 0.0], 0.01)[0] for _ in range(300)]
    assert max(sorties) <= 0.5 + 1e-9
    assert sorties[-1] == pytest.approx(0.5, abs=1e-3)


def test_zone_morte():
    sortie = mp.appliquer_zone_morte(np.zeros(3), np.array([0.01, 0.02, -0.03]), 0.015)
    assert sortie.tolist() == [0.0, 0.02, -0.03]


def test_pas_limite():
    assert mp.pas_limite(0.0, 1.0, 1.0, 0.004) == pytest.approx(0.004)
    assert mp.pas_limite(0.0, -1.0, 1.0, 0.004) == pytest.approx(-0.004)
    assert mp.pas_limite(0.0, 0.001, 1.0, 0.004) == pytest.approx(0.001)


def test_anti_serrage_relache_apres_la_duree():
    a = mp.AntiSerrage(seuil=0.12, duree_max_s=1.0, relache=0.06, temperature_coupure_c=70.0)
    for _ in range(100):  # 0,4 s de serrage : rien ne change
        assert a.corriger(1.0, 1.15, 30.0, 0.004) == 1.0
    assert a.etat == "serre"
    for _ in range(200):  # au-delà d'1 s
        q = a.corriger(1.0, 1.15, 30.0, 0.004)
    assert a.etat == "relache" and q == pytest.approx(1.09)
    assert a.corriger(1.2, 1.15, 30.0, 0.004) == 1.2 and a.etat == "libre"  # on desserre : libre


def test_anti_serrage_coupe_si_chaud_mais_laisse_ouvrir():
    a = mp.AntiSerrage(0.12, 20.0, 0.06, 70.0)
    assert a.corriger(0.5, 1.0, 75.0, 0.004) == 1.0  # plus d'effort de serrage
    assert a.corriger(3.0, 1.0, 75.0, 0.004) == 3.0  # ouvrir reste possible
    assert a.etat == "chaud"
