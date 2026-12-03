"""§15 test 7 — §7 : quaternion incliné de 1 rad -> chute détectée et arrêt,
sans dépendre de z (has_base_pos False, z haut)."""
import numpy as np

from backend import G1_NUM_MOTOR
from runtime import Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy


def test_chute_par_inclinaison_sans_z():
    # pitch = 1 rad -> quat (cos(0.5), 0, sin(0.5), 0) ; z haut, has_base_pos False
    q = np.array([np.cos(0.5), 0.0, np.sin(0.5), 0.0])
    be = FakeDDSBackend(lowstate_after=0, base_quat=q, base_z=0.90)
    be_state_has_z = False
    # simule un backend DDS : has_base_pos False
    orig = be.read_state
    def rs():
        s = orig()
        if s is not None:
            s["has_base_pos"] = False
        return s
    be.read_state = rs
    rt = Runtime(be, FakePolicy(), NullTeleop(),
                 np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                 RuntimeConfig(log_path=""))
    stats = rt.run(5.0)
    assert stats["fallen"] is True
    assert any("CHUTE" in e for e in rt.events)
    assert stats["ticks"] < 100          # arrêt immédiat, pas 2500 ticks
