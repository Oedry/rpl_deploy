"""§15 tests 5 et 6 — §6 : arrêt propre (stop_flag / SIGINT en sim) et L2+B factice."""
import os
import signal
import subprocess
import sys
import time

import numpy as np

from backend import G1_NUM_MOTOR
from runtime import Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy

VENV_PY = "/home/david/rpl_deploy/venv/bin/python"
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _rt(be):
    return Runtime(be, FakePolicy(), NullTeleop(),
                   np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                   RuntimeConfig(log_path=""))


def test_stop_flag_arrete_la_boucle():
    be = FakeDDSBackend(lowstate_after=0)
    rt = _rt(be)
    rt.stop_flag["flag"] = True
    stats = rt.run(5.0)
    assert stats["ticks"] == 0          # arrêt immédiat, pas 2500 ticks
    assert any("signal" in e for e in rt.events)


def test_l2b_arret_urgence():
    be = FakeDDSBackend(lowstate_after=0, remote_keys=(1 << 5) | (1 << 9))
    rt = _rt(be)
    stats = rt.run(5.0)
    assert stats["ticks"] <= 1
    assert any("L2+B" in e for e in rt.events)


def test_sigint_en_sim_arret_propre():
    """Test 5 : SIGINT pendant une sim scriptée -> amorti + fin avant --duration."""
    env = dict(os.environ, MUJOCO_GL="egl")
    p = subprocess.Popen(
        [VENV_PY, "teleop_min/run.py", "--sim", "--pad", "script",
         "--script", "120:0.3,0,0", "--duration", "120", "--log", "/tmp/sigint_test.csv"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # attend le démarrage de la boucle (le sim peut chuter tôt à cause du §4 : on
    # envoie le signal dès que la boucle tourne, avant toute chute)
    lines = []
    deadline = time.time() + 30
    while time.time() < deadline:
        line = p.stdout.readline()
        if not line:
            break
        lines.append(line)
        if "[RUN] backend=" in line:
            break
    p.send_signal(signal.SIGINT)
    out = "".join(lines) + p.communicate(timeout=60)[0]
    assert "arrêt demandé (signal)" in out, out[-2000:]
    assert "[RUN] FIN" in out
    # la boucle s'est arrêtée bien avant les 120 s (60000 ticks)
    import re
    m = re.search(r"ticks=(\d+)", out)
    assert m and int(m.group(1)) < 30000, out[-500:]
