"""§15 test 10 — §10 : advance() cadence sur échéance : dépassement compté si
l'échéance est passée, période max relevée. (Test unitaire sans réseau ni 30 s réels ;
la variante 30 s temps réel reste à jouer en sim sur le robot.)"""
import time

from adapter_dds import DDSBackend


def _be():
    be = object.__new__(DDSBackend)
    be._next = None
    be._overruns = 0
    be._period_max = 0.0
    be._last_adv = None
    return be


def test_echeance_future_sleep_pas_de_depassement(monkeypatch):
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    be = _be()
    be._next = time.monotonic() + 10.0   # échéance dans 10 s
    be.advance(0.002)
    assert be._overruns == 0 and len(sleeps) == 1 and sleeps[0] > 9.0


def test_echeance_passee_compte_un_depassement(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    be = _be()
    be._next = time.monotonic() - 1.0    # échéance passée
    be.advance(0.002)
    assert be._overruns == 1
    assert be._next > time.monotonic() - 1.0   # rééchéancée


def test_periode_max_relevee(monkeypatch):
    real_sleep = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: None)
    be = _be()
    be.advance(0.002)
    real_sleep(0.05)
    be.advance(0.002)
    assert be._period_max >= 0.04
