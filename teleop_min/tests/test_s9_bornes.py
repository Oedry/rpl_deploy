"""§15 test 9 — §9 : manette à fond -> vx <= 0,3 (et vy <= 0,3) dans les consignes,
via la constante partagée limits.py."""
import numpy as np

import limits
from backend import G1_NUM_MOTOR
from runtime import RAMP_S, STAB_S, Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy


class FullThrottleTeleop(NullTeleop):
    def read(self, now):
        return (2.0, 2.0, 2.0), now   # manette à fond


def test_bornes_partagees():
    assert limits.VX_MAX == 0.3 and limits.VX_MIN == 0.0
    assert limits.VY_MAX == 0.3 and limits.VY_MIN == -0.3
    assert limits.WZ_MAX == 0.8
    from teleop import STICK_VX, STICK_VY, STICK_WZ
    from gamepad_conditioning import CLAMP
    assert STICK_VX == 0.3 and STICK_VY == 0.3 and STICK_WZ == 0.8
    assert CLAMP["vx"] == (0.0, 0.3) and CLAMP["vy"] == (-0.3, 0.3)


def test_manette_a_fond_vx_borne_a_03():
    be = FakeDDSBackend(lowstate_after=0)
    rt = Runtime(be, FakePolicy(), FullThrottleTeleop(),
                 np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                 RuntimeConfig(log_path=""))
    rt.run(RAMP_S + STAB_S + 1.0)   # après rampe + stabilisation, la manette est acceptée
    assert 0.0 <= rt.cmd[0] <= 0.3 + 1e-9, f"vx={rt.cmd[0]}"
    assert abs(rt.cmd[1]) <= 0.3 + 1e-9
    assert abs(rt.cmd[2]) <= 0.8 + 1e-9
