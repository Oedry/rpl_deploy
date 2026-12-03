"""§15 test 4 + §4 révisé — rampe < 0,01 rad/tick UNIQUEMENT avec ramp_suspendu ;
démarrage direct si pose OK ; refus (pose_refusee) si d >= POSE_OK_RAD sans l'option."""
import numpy as np

from backend import G1_NUM_MOTOR
from runtime import POSE_OK_RAD, RAMP_S, STAB_S, Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy


def _rt(be, ramp=False):
    return Runtime(be, FakePolicy(), NullTeleop(),
                   np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                   RuntimeConfig(log_path="", ramp_suspendu=ramp))


def test_rampe_douce_uniquement_avec_option_suspendu():
    crouched = np.full(G1_NUM_MOTOR, 0.5)   # d = 0.5 >= POSE_OK_RAD
    be = FakeDDSBackend(lowstate_after=0, joint_q=crouched)
    rt = _rt(be, ramp=True)                  # --ramp-suspendu
    stats = rt.run(RAMP_S + 1.0)
    assert stats["fallen"] is False and not stats["pose_refusee"]
    assert any("rampe appliquée" in e for e in rt.events)
    ramp_cmds = [c["q"] for t, c in be.cmds if t < RAMP_S - 0.01]
    assert len(ramp_cmds) > 100
    assert np.allclose(ramp_cmds[0], crouched, atol=1e-3)
    deltas = np.abs(np.diff(np.array(ramp_cmds), axis=0)).max(axis=1)
    assert deltas.max() < 0.01, f"saut de cible max {deltas.max():.4f} rad/tick"


def test_pose_ok_demarrage_direct_sans_rampe():
    be = FakeDDSBackend(lowstate_after=0, joint_q=np.zeros(G1_NUM_MOTOR))  # d = 0
    rt = _rt(be, ramp=False)
    stats = rt.run(STAB_S + 1.0)
    assert not stats["pose_refusee"]
    assert any("pose OK" in e and "démarrage direct" in e for e in rt.events)
    assert rt._policy_started is True        # policy appelée dès le 1er tick utile
    assert len(be.cmds) > 0


def test_pose_eloignee_refuse_sans_option():
    crouched = np.full(G1_NUM_MOTOR, POSE_OK_RAD + 0.1)
    be = FakeDDSBackend(lowstate_after=0, joint_q=crouched)
    rt = _rt(be, ramp=False)
    stats = rt.run(5.0)
    assert stats["pose_refusee"] is True     # -> code retour 2 côté run.py
    assert len(be.cmds) == 0                 # aucune commande lancée
    assert any("pose trop éloignée" in e and "--ramp-suspendu" in e for e in rt.events)
