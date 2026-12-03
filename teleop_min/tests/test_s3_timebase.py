"""§15 test 3 — §3 : état factice avec tick = 3 600 000 (robot allumé depuis 1 h)
-> la boucle doit tourner --duration secondes (temps relatif), pas finir au 1er tick."""
import numpy as np

from backend import G1_NUM_MOTOR
from runtime import Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy


def test_tick_3600000_tourne_2s():
    be = FakeDDSBackend(tick_ms=3_600_000, lowstate_after=0)
    rt = Runtime(be, FakePolicy(), NullTeleop(),
                 np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                 RuntimeConfig(log_path=""))
    stats = rt.run(2.0)
    # 2 s à 500 Hz = ~1000 ticks ; avant correction : 0 tick (fin immédiate)
    assert stats["ticks"] >= 900, f"fin immédiate: ticks={stats['ticks']}"
    assert stats["fallen"] is False
    assert abs(stats["sim_time_s"] - 2.0) < 0.01
