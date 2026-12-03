"""Lanceur de bout en bout avec un robot cinématique factice (sans MuJoCo) : armement, posture, téléop
synthétique avec perte de main, autotest, retour à la pose de départ, arrêt de la publication."""

from __future__ import annotations

import threading
import time

import pytest

from g1d_mains import __main__ as lanceur
from g1d_mains import sim_mujoco
from g1d_mains.config import pose_depart_sim
from g1d_mains.messages import EtatBas
from g1d_mains.slots import N_EMPLACEMENTS, PINCES, TABLE


class RobotCinematique:
    """Chaque moteur en mode 1 rejoint sa consigne avec une constante de temps de 50 ms ; sans commande
    depuis 0,3 s, les coudes retombent (comme le vrai robot qui décroche)."""

    instances: list[RobotCinematique] = []

    def __init__(self, cfg):
        self.q = [0.0] * N_EMPLACEMENTS
        for i, v in pose_depart_sim(cfg).items():
            self.q[i] = v
        for i in PINCES.values():
            self.q[i] = 2.6
        self.abonnes = []
        self.cmd = None
        self.t_cmd = -1.0
        self.recus = 0
        self.verrou = threading.Lock()
        self.m = self.d = None
        RobotCinematique.instances.append(self)

    def abonner(self, rappel):
        self.abonnes.append(rappel)

    def recevoir(self, cmd):
        assert cmd.crc == sim_mujoco.crc_interne(cmd)
        with self.verrou:
            self.cmd, self.t_cmd = cmd, time.monotonic()
            self.recus += 1

    def etat(self):
        return EtatBas(
            0,
            tuple(self.q),
            (0.0,) * N_EMPLACEMENTS,
            (30.0,) * N_EMPLACEMENTS,
            (0,) * N_EMPLACEMENTS,
            time.monotonic(),
        )

    def executer(self, arret, viewer=None, temps_reel=True):
        while not arret.is_set():
            with self.verrou:
                cmd, frais = self.cmd, time.monotonic() - self.t_cmd < 0.3
            for i in TABLE:
                if cmd is not None and frais and cmd.motor_cmd[i].mode == 1:
                    self.q[i] += (cmd.motor_cmd[i].q - self.q[i]) * 0.002 / 0.05
                elif i in (18, 25):
                    self.q[i] = min(self.q[i] + 0.002, 1.5)
            etat = self.etat()
            for r in self.abonnes:
                r(etat)
            time.sleep(0.002)


def test_bout_en_bout_synthetique(monkeypatch, capsys):
    monkeypatch.setattr(sim_mujoco, "EmulateurG1D", RobotCinematique)
    monkeypatch.setattr("sys.stdin", iter(()))
    code = lanceur.main([
        "--mode",
        "sim",
        "--source",
        "synthetique",
        "--headless",
        "--duree",
        "16",
        "--verifier",
    ])
    sortie = capsys.readouterr().out
    assert code == 0, sortie
    assert "[VERIF] OK" in sortie
    assert "mise en posture : atteint" in sortie
    assert "main left PERDUE" in sortie and sortie.count("main left VUE") == 2
    assert "retour des bras à la pose de départ : atteint" in sortie
    robot = RobotCinematique.instances[-1]
    assert robot.q[18] == pytest.approx(1.2, abs=0.05)  # revenu bras pendant avant l'arrêt


def test_ctrl_c_retour_puis_arret(monkeypatch, capsys):
    import _thread

    monkeypatch.setattr(sim_mujoco, "EmulateurG1D", RobotCinematique)
    monkeypatch.setattr("sys.stdin", iter(()))
    minuteur = threading.Timer(8.0, _thread.interrupt_main)  # Ctrl-C pendant la téléop
    minuteur.start()
    try:
        code = lanceur.main(["--mode", "sim", "--source", "synthetique", "--headless"])
    finally:
        minuteur.cancel()
    sortie = capsys.readouterr().out
    assert code == 0, sortie
    assert "Ctrl-C" in sortie
    i_retour = sortie.index("retour des bras à la pose de départ : atteint")
    assert i_retour < sortie.index("publication arrêtée")  # retour d'abord, arrêt ensuite
    robot = RobotCinematique.instances[-1]
    assert robot.q[18] == pytest.approx(1.2, abs=0.05)
