"""Tests de la logique de sécurité. Lancer : python3 test_teleop_core.py"""

from teleop_core import Limits, TeleopCore


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def make():
    c = Clock()
    return TeleopCore(Limits(), clock=c), c


def run(core, clk, seconds, hz=20):
    out = None
    for _ in range(int(seconds * hz)):
        clk.advance(1.0 / hz)
        out = core.tick()
    return out


def test_idle_is_zero():
    core, clk = make()
    assert run(core, clk, 1.0) == (0.0, 0.0, 0.0)
    assert core.s.source == "idle"


def test_human_needs_deadman():
    core, clk = make()
    core.human_input(1.0, 0.0, 0.0, deadman=False)
    assert run(core, clk, 1.0) == (0.0, 0.0, 0.0)


def test_human_scaled_and_capped():
    core, clk = make()
    core.set_speed_scale(0.5)
    for _ in range(40):
        core.human_input(5.0, 0.0, 0.0, deadman=True)   # entrée hors bornes
        clk.advance(0.05)
        out = core.tick()
    assert abs(out[0] - 0.6 * 0.5) < 1e-9, out
    assert core.s.source == "human"


def test_human_input_times_out():
    core, clk = make()
    core.human_input(1.0, 0.0, 0.0, deadman=True)
    run(core, clk, 0.5)
    out = run(core, clk, 2.0)       # plus aucun message de l'UI
    assert out == (0.0, 0.0, 0.0)


def test_accel_ramp_is_limited():
    core, clk = make()
    core.set_speed_scale(1.0)
    core.human_input(1.0, 0.0, 0.0, deadman=True)
    clk.advance(0.05)
    out = core.tick()
    assert out[0] <= 1.5 * 0.05 + 1e-9, out        # pas de saut de consigne


def test_agent_refused_when_not_armed():
    core, clk = make()
    ok, msg, _ = core.agent_command(0.2, 0, 0, 1.0)
    assert not ok and "armé" in msg


def test_agent_capped_in_speed_and_duration():
    core, clk = make()
    core.arm_agent(True)
    ok, msg, applied = core.agent_command(5.0, 5.0, 5.0, 60.0)
    assert ok
    assert applied == {"vx": 0.3, "vy": 0.2, "wz": 0.5, "duration": 3.0}
    out = run(core, clk, 2.0)
    assert abs(out[0] - 0.3) < 1e-9 and core.s.source == "agent"
    out = run(core, clk, 2.0)                       # > 3 s : expirée
    assert out == (0.0, 0.0, 0.0) and core.s.source == "idle"


def test_human_overrides_agent():
    core, clk = make()
    core.arm_agent(True)
    core.agent_command(0.3, 0, 0, 3.0)
    run(core, clk, 0.5)
    core.human_input(0.0, 0.0, 0.0, deadman=True)   # l'opérateur tient le deadman
    run(core, clk, 0.3)
    assert core.s.source == "human"
    ok, msg, _ = core.agent_command(0.3, 0, 0, 1.0)
    assert not ok and "tient" in msg
    # une fois relâché, l'ancienne commande agent NE reprend PAS
    core.human_input(0.0, 0.0, 0.0, deadman=False)
    out = run(core, clk, 1.0)
    assert out == (0.0, 0.0, 0.0)


def test_estop_latches_and_only_human_resets():
    core, clk = make()
    core.arm_agent(True)
    core.agent_command(0.3, 0, 0, 3.0)
    run(core, clk, 1.0)
    ok, _ = core.set_estop(True, by_human=False)    # l'agent peut déclencher
    assert ok and core.s.out == (0.0, 0.0, 0.0)
    assert run(core, clk, 1.0) == (0.0, 0.0, 0.0)
    ok, _ = core.set_estop(False, by_human=False)   # mais pas lever
    assert not ok and core.s.estop
    ok, msg, _ = core.agent_command(0.3, 0, 0, 1.0)
    assert not ok
    core.human_input(1.0, 0.0, 0.0, deadman=True)
    assert run(core, clk, 0.5) == (0.0, 0.0, 0.0)   # l'humain non plus tant que latché
    ok, _ = core.set_estop(False, by_human=True)
    assert ok and not core.s.estop and not core.s.agent_armed   # agent désarmé au reset


def test_disarm_cancels_agent_motion():
    core, clk = make()
    core.arm_agent(True)
    core.agent_command(0.3, 0, 0, 3.0)
    run(core, clk, 0.5)
    core.arm_agent(False)
    out = run(core, clk, 1.0)
    assert out == (0.0, 0.0, 0.0)


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests OK")
