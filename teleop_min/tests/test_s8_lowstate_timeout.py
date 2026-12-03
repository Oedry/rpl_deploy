"""§15 test 8 — §8 : lowstate figé depuis > 0,05 s -> read_state() renvoie None
(puis amorti/fin côté runtime). Test unitaire sur DDSBackend sans réseau."""
import time
from types import SimpleNamespace

import numpy as np

from adapter_dds import DDSBackend, LOWSTATE_TIMEOUT


def _be():
    be = object.__new__(DDSBackend)
    import threading
    be._lock = threading.Lock()
    be._lowstate = None
    be._lowstate_t = -1.0
    return be


def _msg():
    imu = SimpleNamespace(quaternion=[1.0, 0, 0, 0], gyroscope=[0, 0, 0],
                          accelerometer=[0, 0, -9.81], rpy=[0, 0, 0])
    motors = [SimpleNamespace(q=0.0, dq=0.0) for _ in range(29)]
    return SimpleNamespace(tick=1000, imu_state=imu, mode_machine=0,
                           wireless_remote=bytes(32), motor_state=motors)


def test_lowstate_frais_renvoie_etat():
    be = _be()
    be._on_lowstate(_msg())
    s = be.read_state()
    assert s is not None and "remote_keys" in s and s["has_base_pos"] is False


def test_lowstate_perime_renvoie_none():
    be = _be()
    be._on_lowstate(_msg())
    with be._lock:
        be._lowstate_t = time.monotonic() - (LOWSTATE_TIMEOUT + 0.1)   # figé depuis 150 ms
    assert be.read_state() is None


def test_jamais_recu_renvoie_none():
    assert _be().read_state() is None
