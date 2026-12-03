"""§5 — test avec client MotionSwitcherClient factice (aucun réseau) :
- mode actif puis relâché -> ReleaseMode appelé, pas d'erreur ;
- mode toujours actif -> RuntimeError (refus de démarrer)."""
import time

import pytest

import adapter_dds
from adapter_dds import DDSBackend


class FakeMSC:
    instances = []

    def __init__(self, names):
        self.names = list(names)
        self.released = 0
        FakeMSC.instances.append(self)

    def SetTimeout(self, t):
        pass

    def Init(self):
        pass

    def CheckMode(self):
        if not self.names:
            return 0, {"name": ""}
        return 0, {"name": self.names.pop(0)}

    def ReleaseMode(self):
        self.released += 1


def _patch(monkeypatch, names):
    import unitree_sdk2py.comm.motion_switcher.motion_switcher_client as msc_mod
    monkeypatch.setattr(msc_mod, "MotionSwitcherClient",
                        lambda: FakeMSC(names))
    monkeypatch.setattr(time, "sleep", lambda s: None)


def test_mode_releaze_puis_ok(monkeypatch):
    _patch(monkeypatch, ["walk", "walk"])
    be = object.__new__(DDSBackend)
    be._release_unitree_mode()          # ne doit pas lever
    assert FakeMSC.instances[-1].released == 2


def test_mode_toujours_actif_refus(monkeypatch):
    _patch(monkeypatch, ["walk"] * 20)
    be = object.__new__(DDSBackend)
    with pytest.raises(RuntimeError, match="refus de démarrer"):
        be._release_unitree_mode()
