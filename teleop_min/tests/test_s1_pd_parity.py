"""§15 test 1 — Parité sim/réel : la loi moteur kp*(q_des-q)+kd*(dq_des-dq)+tau
appliquée par adapter_mujoco à partir du LowCmd doit donner le même couple que le
driver réel calculerait depuis ce LowCmd."""
import numpy as np

from backend import G1_NUM_MOTOR
from runtime import Runtime, RuntimeConfig
from teleop import NullTeleop
from tests.fake_backend import FakeDDSBackend, FakePolicy


def _run_fake_and_record():
    be = FakeDDSBackend(lowstate_after=0)
    rt = Runtime(be, FakePolicy(), NullTeleop(),
                 np.full(G1_NUM_MOTOR, 40.0), np.full(G1_NUM_MOTOR, 2.0),
                 RuntimeConfig(log_path=""))
    stats = rt.run(0.1)
    assert stats["fallen"] is False
    assert len(be.cmds) > 0
    return be.cmds


def test_lowcmd_tau_zero_et_moteur_applique_la_loi():
    cmds = _run_fake_and_record()
    t, cmd = cmds[-1]
    # §1 : tau précalculé côté PC = 0, le PD part en q/kp/kd
    assert np.allclose(cmd["tau"], 0.0)
    assert np.any(cmd["kp"] != 0.0) and np.any(cmd["kd"] != 0.0)
    # le driver réel calculerait :
    q, dq = np.full(G1_NUM_MOTOR, 0.1), np.full(G1_NUM_MOTOR, 0.01)
    tau_driver = cmd["kp"] * (cmd["q"] - q) + cmd["kd"] * (cmd["dq"] - dq) + cmd["tau"]
    # la sim doit appliquer exactement cette loi à partir du même LowCmd :
    from adapter_mujoco import MuJoCoBackend
    import os
    scene = os.path.join(os.path.dirname(__file__), "..", "scene", "rpl_flat_43dof.xml")
    sim = MuJoCoBackend(scene, spawner=lambda m, d: None)
    sim.spawned = True
    sim.write_cmd(cmd)
    sim.d.qpos[sim.qposadr] = q
    sim.d.qvel[sim.dofadr] = dq
    tau_sim = sim._motor_law_tau()
    assert np.allclose(tau_sim, tau_driver, atol=1e-4), \
        f"écart sim/réel : {np.abs(tau_sim - tau_driver).max()}"
