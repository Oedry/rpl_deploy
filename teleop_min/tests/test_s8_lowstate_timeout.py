"""§15 test 8 — §8+§14 : lowstate figé (tick inchangé) depuis > 0,05 s -> read_state()
renvoie None ; garde inactif -> None. Test sur DDSBackend + FakeGarde, sans réseau."""
import time
from types import SimpleNamespace

from adapter_dds import DDSBackend, LOWSTATE_TIMEOUT
from tests.fake_garde import FakeGarde


def _msg(tick=1000):
    imu = SimpleNamespace(quaternion=[1.0, 0, 0, 0], gyroscope=[0, 0, 0],
                          accelerometer=[0, 0, -9.81], rpy=[0, 0, 0])
    motors = [SimpleNamespace(q=0.0, dq=0.0) for _ in range(29)]
    return SimpleNamespace(tick=tick, imu_state=imu, mode_machine=0,
                           wireless_remote=bytes(32), motor_state=motors)


def _be(etat):
    be = object.__new__(DDSBackend)
    be.garde = FakeGarde(etat=etat)
    be._cmd = be.garde.nouvelle_commande()
    be._last_tick = None
    be._t_tick = -1.0
    return be


def test_lowstate_frais_renvoie_etat():
    be = _be(_msg())
    s = be.read_state()
    assert s is not None and "remote_keys" in s and s["has_base_pos"] is False
    assert be.is_active() is True


def test_lowstate_fige_renvoie_none():
    be = _be(_msg(tick=42))
    assert be.read_state() is not None          # 1er tick vu -> frais
    be._t_tick = time.monotonic() - (LOWSTATE_TIMEOUT + 0.1)   # tick 42 figé depuis 150 ms
    assert be.read_state() is None


def test_garde_inactif_renvoie_none():
    be = _be(_msg())
    be.garde.arreter("test")
    assert be.read_state() is None
    assert be.is_active() is False
