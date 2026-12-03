"""§15 test 4 — §4 : départ d'une pose accroupie -> max |delta target| par tick < 0,01 rad
pendant la montée (les cibles publiées sont les cmd["q"] enregistrés)."""
import numpy as np

from backend import G1_NUM_MOTOR
from runtime import RAMP_S, Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy


def test_rampe_douce_depuis_pose_accroupie():
    crouched = np.full(G1_NUM_MOTOR, 0.5)   # pose accroupie fictive
    be = FakeDDSBackend(lowstate_after=0, joint_q=crouched)
    rt = Runtime(be, FakePolicy(), NullTeleop(),
                 np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                 RuntimeConfig(log_path=""))
    stats = rt.run(RAMP_S + 1.0)
    assert stats["fallen"] is False
    ramp_cmds = [c["q"] for t, c in be.cmds if t < RAMP_S - 0.01]
    assert len(ramp_cmds) > 100
    # la 1re cible part de la pose mesurée
    assert np.allclose(ramp_cmds[0], crouched, atol=1e-3)
    deltas = np.abs(np.diff(np.array(ramp_cmds), axis=0)).max(axis=1)
    assert deltas.max() < 0.01, f"saut de cible max {deltas.max():.4f} rad/tick"
