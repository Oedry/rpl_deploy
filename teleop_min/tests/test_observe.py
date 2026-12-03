"""C1 --observe : (a) aucun publisher/ReleaseMode/SelectMode/Garde instancié (mocks),
(b) le source d'observe.py ne contient aucun terme interdit, (c) affichage avec lowstate factice."""
import os
import sys
from types import SimpleNamespace

import numpy as np

import observe

SRC = os.path.join(os.path.dirname(__file__), "..", "observe.py")


def test_b_source_interdit_absent():
    src = open(SRC).read()
    # usages réels interdits (pas la mention dans la docstring "N'importe PAS ...")
    for terme in ("import garde", "from garde", "ChannelPublisher(", "ReleaseMode(",
                  "SelectMode(", "Garde("):
        assert terme not in src, f"usage interdit présent dans observe.py : {terme}"


def test_a_aucun_publisher_ni_mode_switch_ni_garde(monkeypatch, capsys):
    calls = {"pub": 0, "release": 0, "select": 0, "garde": 0}

    import unitree_sdk2py.core.channel as chan
    class FakeSub:
        def __init__(self, name, type): pass
        def Init(self, handler, q): self.handler = handler
        def Close(self): pass
    monkeypatch.setattr(chan, "ChannelSubscriber", FakeSub)
    monkeypatch.setattr(chan, "ChannelFactoryInitialize", lambda *a: None)
    class FakePub:
        def __init__(self, *a): calls["pub"] += 1
    monkeypatch.setattr(chan, "ChannelPublisher", FakePub, raising=False)

    import unitree_sdk2py.comm.motion_switcher.motion_switcher_client as msc_mod
    class FakeMSC:
        def SetTimeout(self, t): pass
        def Init(self): pass
        def CheckMode(self): return 0, {"name": ""}
        def ReleaseMode(self): calls["release"] += 1
        def SelectMode(self, n): calls["select"] += 1
    monkeypatch.setattr(msc_mod, "MotionSwitcherClient", FakeMSC)

    import garde_bas_niveau
    orig = garde_bas_niveau.Garde
    class FakeGarde:
        def __init__(self, *a, **k): calls["garde"] += 1
    monkeypatch.setattr(garde_bas_niveau, "Garde", FakeGarde)

    # lowstate factice injecté via le handler du subscriber
    imu = SimpleNamespace(quaternion=[1.0, 0, 0, 0], gyroscope=[0.1, 0, 0],
                          accelerometer=[0, 0, -9.81])
    msg = SimpleNamespace(tick=123, mode_machine=4, imu_state=imu,
                          wireless_remote=bytes(32),
                          motor_state=[SimpleNamespace(q=0.01 * i, dq=0.0) for i in range(29)])
    subs = []
    class Sub2(FakeSub):
        def Init(self, handler, q):
            super().Init(handler, q); subs.append(self)
    monkeypatch.setattr(chan, "ChannelSubscriber", Sub2)
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda s: subs[0].handler(msg) if subs else None)

    rc = observe.run_observe(iface="", duree=0.01, log_dir="")
    assert rc == 0
    assert calls == {"pub": 0, "release": 0, "select": 0, "garde": 0}, calls
    monkeypatch.setattr(garde_bas_niveau, "Garde", orig)


def test_c_affichage_lowstate_factice(monkeypatch, capsys):
    # tableau final trié par écart décroissant (via run_observe mocké comme ci-dessus)
    import unitree_sdk2py.core.channel as chan
    imu = SimpleNamespace(quaternion=[1.0, 0, 0, 0], gyroscope=[0, 0, 0],
                          accelerometer=[0, 0, -9.81])
    from policy_fastsac import DEFAULT29
    qs = list(DEFAULT29)
    qs[3] += 0.9   # left_knee_joint : ecart 0.900 -> joint le plus éloigné
    msg = SimpleNamespace(tick=7, mode_machine=4, imu_state=imu, wireless_remote=bytes(32),
                          motor_state=[SimpleNamespace(q=q, dq=0.0) for q in qs])
    subs = []
    class Sub3:
        def __init__(self, n, t): pass
        def Init(self, h, q): subs.append(h)
        def Close(self): pass
    monkeypatch.setattr(chan, "ChannelSubscriber", Sub3)
    monkeypatch.setattr(chan, "ChannelFactoryInitialize", lambda *a: None)
    import unitree_sdk2py.comm.motion_switcher.motion_switcher_client as msc_mod
    class FakeMSC2:
        def SetTimeout(self, t): pass
        def Init(self): pass
        def CheckMode(self): return 1, None
    monkeypatch.setattr(msc_mod, "MotionSwitcherClient", FakeMSC2)
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda s: subs[0](msg))
    rc = observe.run_observe(iface="", duree=0.01, log_dir="")
    out = capsys.readouterr().out
    assert rc == 0 and "left_knee_joint" in out and "d=0.900" in out
