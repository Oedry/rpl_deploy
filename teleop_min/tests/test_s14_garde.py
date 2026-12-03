"""§14 étape 8 — tests avec FakeGarde (TESTS UNIQUEMENT, jamais --robot) :
(a) write_cmd remplit les 29 moteurs, (b) read_state None si garde inactif,
(c) le runtime s'arrête quand le garde s'arrête, (d) shutdown ne publie rien en DDS,
(e) la pré-vérification des gains refuse un kp trop haut."""
import numpy as np
import pytest

from adapter_dds import DDSBackend
from backend import G1_NUM_MOTOR, make_lowcmd
from run import garde_clip_report
from runtime import Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy
from tests.fake_garde import FakeGarde


def _dds_be():
    be = object.__new__(DDSBackend)
    be.garde = FakeGarde()
    be._cmd = be.garde.nouvelle_commande()
    be._last_tick = None
    be._t_tick = -1.0
    return be


def _lowcmd():
    c = make_lowcmd()
    c["q"] = np.full(G1_NUM_MOTOR, 0.1, dtype=np.float32)
    c["kp"] = np.full(G1_NUM_MOTOR, 40.0, dtype=np.float32)
    c["kd"] = np.full(G1_NUM_MOTOR, 2.0, dtype=np.float32)
    return c


def test_a_write_cmd_remplit_29_moteurs():
    be = _dds_be()
    be.write_cmd(_lowcmd())
    rec = be.garde.recus[-1][1]
    for i in range(G1_NUM_MOTOR):
        m = rec.motor_cmd[i]
        assert m.mode == 1 and m.q == pytest.approx(0.1) and m.kp == pytest.approx(40.0)


def test_b_read_state_none_si_garde_inactif():
    be = _dds_be()
    be.garde.arreter("test")
    assert be.read_state() is None and be.is_active() is False


def test_c_runtime_s_arrete_quand_garde_s_arrete():
    class GardeBackend(FakeDDSBackend):
        def is_active(self):
            return self._reads < 50
    be = GardeBackend(lowstate_after=0)
    rt = Runtime(be, FakePolicy(), NullTeleop(),
                 np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                 RuntimeConfig(log_path=""))
    stats = rt.run(5.0)
    assert stats["ticks"] <= 51
    assert any("backend inactif" in e for e in rt.events)


def test_d_shutdown_ne_publie_rien_en_dds():
    be = _dds_be()
    rt = Runtime(be, FakePolicy(), NullTeleop(),
                 np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                 RuntimeConfig(log_path=""))
    rt.shutdown(duree=0.05)
    assert len(be.garde.recus) == 0      # l'amorti est fait par garde.fermer() via close()


def test_e_precheck_gains_refuse_kp_trop_haut():
    g = FakeGarde()
    kps = np.full(G1_NUM_MOTOR, 40.0)
    kds = np.full(G1_NUM_MOTOR, 2.0)
    assert garde_clip_report(g, kps, kds) == []          # OK
    kps[3] = 200.0                                        # > kp_max jambes (150)
    kds[3] = 6.0                                          # > kd_max (5.0)
    dep = garde_clip_report(g, kps, kds)
    assert len(dep) == 1 and dep[0][0] == "left_knee_joint"
