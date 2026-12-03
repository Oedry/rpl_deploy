"""Transport DDS : appels au SDK Unitree (SDK factice : vérifie l'usage, pas le réseau)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from g1d_mains.messages import CommandeBasse


@pytest.fixture
def sdk(monkeypatch):
    journal = {"init": None, "pub": [], "sub": [], "ecrits": []}

    class Pub:
        def __init__(self, topic, typ):
            journal["pub"].append(topic)

        def Init(self):  # noqa: N802 - nom de l'API Unitree
            pass

        def Write(self, msg):  # noqa: N802
            journal["ecrits"].append(msg)

    class Sub:
        def __init__(self, topic, typ):
            journal["sub"].append(topic)

        def Init(self, rappel, profondeur):  # noqa: N802
            journal["rappel"] = rappel

    class Crc:
        def Crc(self, msg):  # noqa: N802
            return 42

    def init(domaine, interface):
        journal["init"] = (domaine, interface)

    mods = {
        "unitree_sdk2py": types.ModuleType("u"),
        "unitree_sdk2py.core": types.ModuleType("u.c"),
        "unitree_sdk2py.core.channel": SimpleNamespace(
            ChannelFactoryInitialize=init, ChannelPublisher=Pub, ChannelSubscriber=Sub
        ),
        "unitree_sdk2py.idl": types.ModuleType("u.i"),
        "unitree_sdk2py.idl.default": SimpleNamespace(unitree_hg_msg_dds__LowCmd_=CommandeBasse),
        "unitree_sdk2py.idl.unitree_hg": types.ModuleType("u.i.h"),
        "unitree_sdk2py.idl.unitree_hg.msg": types.ModuleType("u.i.h.m"),
        "unitree_sdk2py.idl.unitree_hg.msg.dds_": SimpleNamespace(LowCmd_=object, LowState_=object),
        "unitree_sdk2py.utils": types.ModuleType("u.u"),
        "unitree_sdk2py.utils.crc": SimpleNamespace(CRC=Crc),
    }
    for nom, mod in mods.items():
        monkeypatch.setitem(sys.modules, nom, mod)
    return journal


def test_topics_domaine_crc(sdk):
    from g1d_mains.transport_dds import TransportDDS

    t = TransportDDS(0, "enp3s0")
    assert sdk["init"] == (0, "enp3s0") and sdk["pub"] == ["rt/lowcmd"]
    recus = []
    t.demarrer(recus.append)
    assert sdk["sub"] == ["rt/lowstate"]
    moteur = SimpleNamespace(q=1.0, dq=0.0, temperature=[40, 55], motorstate=0)
    sdk["rappel"](SimpleNamespace(mode_machine=7, motor_state=[moteur] * 35))
    assert recus[0].mode_machine == 7 and recus[0].temperature[0] == 55.0
    cmd = t.nouvelle_commande()
    t.signer(cmd)
    t.publier(cmd)
    assert cmd.crc == 42 and sdk["ecrits"] == [cmd]


def test_message_illisible_compte_et_ecrit(sdk, capsys):
    from g1d_mains.transport_dds import TransportDDS

    t = TransportDDS(1, "lo")
    t.demarrer(lambda e: None)
    sdk["rappel"](SimpleNamespace(mode_machine=7))  # pas de motor_state
    assert t.n_erreurs_reception == 1
    assert "illisible" in capsys.readouterr().out
