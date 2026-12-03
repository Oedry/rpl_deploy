"""Backend factice headless (aucun réseau, aucun robot) pour les tests §15.

Enregistre toutes les commandes passées à write_cmd() (liste horodatée).
"""
import time

import numpy as np

from backend import G1_NUM_MOTOR, make_lowcmd


class FakeDDSBackend:
    """Imite l'interface publique de DDSBackend sans réseau."""

    name = "fake-dds"

    def __init__(self, tick_ms=0, lowstate_after=float("inf"),
                 lowstate_freeze_after=None, lowstate_drop_after=None,
                 joint_q=None, base_z=0.74, remote_keys=0, base_quat=None):
        self.tick_ms = tick_ms
        self.lowstate_after = lowstate_after
        self.lowstate_freeze_after = lowstate_freeze_after
        self.lowstate_drop_after = lowstate_drop_after
        self._reads = 0
        self._frozen = None
        self._t0 = time.monotonic()
        self.cmds = []            # (t, copie du lowcmd)
        self.adv = 0.0
        self.joint_q = (np.zeros(G1_NUM_MOTOR) if joint_q is None
                        else np.asarray(joint_q, dtype=np.float64))
        self.base_z = base_z
        self.remote_keys = remote_keys
        self.base_quat = base_quat
        self.should_stop = False

    def read_state(self):
        self._reads += 1
        if self._reads <= self.lowstate_after:
            return None
        if (self.lowstate_drop_after is not None
                and self._reads > self.lowstate_drop_after):
            return None  # perte du lowstate (§8)
        if (self.lowstate_freeze_after is not None
                and self._reads > self.lowstate_freeze_after):
            return self._frozen  # état figé (bug §8 simulé)
        t = self.tick_ms / 1000.0 + self.adv
        st = {
            "t": t,
            "base_pos": np.array([0.0, 0.0, self.base_z]),
            "base_quat": (np.array([1.0, 0.0, 0.0, 0.0]) if self.base_quat is None
                          else np.asarray(self.base_quat, dtype=np.float64)),
            "base_lin_vel": np.zeros(3),
            "base_ang_vel": np.zeros(3),
            "imu_quaternion": (np.array([1.0, 0.0, 0.0, 0.0]) if self.base_quat is None
                               else np.asarray(self.base_quat, dtype=np.float64)),
            "imu_gyroscope": np.zeros(3),
            "imu_accelerometer": np.array([0.0, 0.0, -9.81]),
            "joint_q": self.joint_q.copy(),
            "joint_dq": np.zeros(G1_NUM_MOTOR),
            "mode_machine": 0,
            "has_base_pos": True,
            "remote_keys": self.remote_keys,
        }
        self._frozen = st
        return st

    def write_cmd(self, cmd):
        c = make_lowcmd()
        for k in c:
            v = cmd[k]
            c[k] = np.array(v, dtype=np.float32) if hasattr(v, "__len__") else v
        self.cmds.append((self.adv, c))

    def advance(self, dt):
        self.adv += dt

    def is_active(self):
        return True

    def close(self):
        pass


class FakePolicy:
    """Policy factice : interface lane/reset/step de FastsacPolicy."""

    def __init__(self):
        from types import SimpleNamespace
        self.lane = SimpleNamespace(default_angles=np.zeros(G1_NUM_MOTOR))
        self.steps = 0

    def reset(self, state, cmd, base_height=0.74):
        pass

    def step(self, state, cmd, base_height=0.74):
        self.steps += 1
        return np.zeros(G1_NUM_MOTOR)
