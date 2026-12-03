"""§15 test 2 — §2 : aucun message publié avant le premier lowstate ;
perte en cours de route -> commande d'amorti (kd>0, kp=tau=0) puis fin."""
import numpy as np

from backend import G1_NUM_MOTOR
from runtime import Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy


def _rt(be):
    return Runtime(be, FakePolicy(), NullTeleop(),
                   np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                   RuntimeConfig(log_path=""))


def test_rien_publie_avant_premier_lowstate():
    be = FakeDDSBackend(lowstate_after=10_000)   # jamais d'état pendant le run
    rt = _rt(be)
    stats = rt.run(0.2)
    assert len(be.cmds) == 0, f"{len(be.cmds)} commandes publiées sans lowstate"
    assert stats["ticks"] > 0


def test_amorti_apres_perte_lowstate():
    be = FakeDDSBackend(lowstate_after=0, lowstate_drop_after=100)  # état 100 ticks puis perdu
    rt = _rt(be)
    rt.run(2.0)
    assert len(be.cmds) > 100
    damping = [c for t, c in be.cmds[100:]]
    assert len(damping) > 0
    for c in damping:
        assert np.allclose(c["kp"], 0.0) and np.allclose(c["tau"], 0.0)
        assert np.all(c["kd"] > 0.0)          # amorti : kd > 0
    assert any("amorti" in e for e in rt.events)
