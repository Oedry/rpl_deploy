"""Émulateur MuJoCo et boucle complète. Ignorés si MuJoCo n'est pas installé."""

from __future__ import annotations

import threading
import time

import pytest

mujoco = pytest.importorskip("mujoco")

from g1d_mains.config import pose_posture  # noqa: E402
from g1d_mains.pont import PontMains  # noqa: E402
from g1d_mains.sim_mujoco import EmulateurG1D, TransportMuJoCo  # noqa: E402
from g1d_mains.slots import PINCES, POIGNETS  # noqa: E402


def test_chaque_emplacement_a_son_articulation(cfg):
    emu = EmulateurG1D(cfg)
    assert set(emu.machoires) == {31, 33}
    assert {19, 20, 21, 26, 27, 28, 15, 18, 12} <= set(emu.moteurs)


def test_sans_commande_les_bras_tombent(cfg):
    emu = EmulateurG1D(cfg)
    coude0 = emu.etat().q[18]
    for _ in range(1000):
        emu.pas()
    assert emu.etat().q[18] > coude0 + 0.05  # le coude retombe vers le bas (angle positif)


def test_posture_puis_poignet_et_pince(cfg):
    emu = EmulateurG1D(cfg)
    arret = threading.Event()
    fil = threading.Thread(target=emu.executer, args=(arret,), daemon=True)
    fil.start()
    pont = PontMains(TransportMuJoCo(emu), cfg, envoyer=True, journal=lambda _m: None)
    pont.armer()
    pont.demarrer()
    try:
        but = pose_posture(cfg)
        pont.viser_pose(but)
        assert pont.attendre(but, delai_s=15.0)
        time.sleep(1.0)
        etat = emu.etat()
        assert (
            abs(etat.q[18]) < 0.08 and abs(etat.q[25]) < 0.08
        )  # avant-bras à l'horizontale (affaissement < 5°)
        pont.viser(POIGNETS["left"][0], 0.5)
        pont.viser(PINCES["left"], 5.2)
        time.sleep(3.0)
        etat = emu.etat()
        assert etat.q[19] == pytest.approx(0.5, abs=0.05)
        assert etat.q[31] == pytest.approx(5.2, abs=0.2)
    finally:
        pont.arreter()
        arret.set()
        fil.join(timeout=2.0)


def test_cameras_simulees_rendent_des_images(cfg):
    from g1d_mains.sim_mujoco import RenduCameras

    emu = EmulateurG1D(cfg)
    noms = list(cfg["cameras"]["flux"])
    try:
        rendu = RenduCameras(emu, noms, 240, 320)
    except Exception as e:  # noqa: BLE001 - pas d'OpenGL hors écran sur cette machine
        pytest.skip(f"rendu hors écran indisponible (essayer MUJOCO_GL=egl) : {e!r}")
    try:
        images = rendu.images()
    finally:
        rendu.fermer()
    assert set(images) == set(noms)
    for image in images.values():
        assert image.shape == (240, 320, 3) and image.std() > 1.0  # pas une image uniforme
