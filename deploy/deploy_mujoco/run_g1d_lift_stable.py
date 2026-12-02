
import numpy as np
import mujoco as mj

from controllers.g1d import G1DController
from run_g1d import main


KP = 25.0
KD = 10.0
MAX_ACCEL = 1.5
MAX_FORCE = 500.0

original_init = G1DController.__init__
original_apply = G1DController.apply


def new_init(self, model, data, *args, **kwargs):
    original_init(self, model, data, *args, **kwargs)
    self.lift_model = model
    self.lift_axes = []

    for name in self.lift:
        j, q, v, a = map(int, self.idx[name])

        if (
            model.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT
            or model.actuator_trnid[a, 0] != j
            or model.actuator_dyntype[a] != mj.mjtDyn.mjDYN_NONE
            or model.actuator_gaintype[a] != mj.mjtGain.mjGAIN_FIXED
            or model.actuator_biastype[a] != mj.mjtBias.mjBIAS_NONE
        ):
            raise RuntimeError(
                f"Actionneur incompatible : {name}"
            )

        gear = float(model.actuator_gear[a, 0])
        gain = float(model.actuator_gainprm[a, 0])

        if abs(gear * gain) < 1e-12:
            raise RuntimeError(f"Transmission nulle : {name}")

        self.lift_axes.append((name, q, v, a, gear, gain))

    self.lift_acc = np.zeros(model.nv)
    self.lift_inertial = np.zeros(model.nv)

    print("[Lift V3] Controle dynamique couple active")


def stable_apply(self, dt):
    # Conservation du controle original des autres articulations
    original_apply(self, dt)

    m = self.lift_model
    d = self.d

    # Actualisation des termes dynamiques
    mj.mj_forward(m, d)

    self.lift_acc.fill(0.0)

    # Calcul des accelerations de reference
    for name, q, v, a, gear, gain in self.lift_axes:
        error = self.target[name] - d.qpos[q]

        acc = KP * error - KD * d.qvel[v]

        self.lift_acc[v] = np.clip(
            acc, -MAX_ACCEL, MAX_ACCEL
        )

    # Produit matrice de masse / acceleration
    mj.mj_mulM(
        m, d, self.lift_inertial, self.lift_acc
    )

    # Compensation des efforts de biais
    for name, q, v, a, gear, gain in self.lift_axes:
        force = (
            self.lift_inertial[v]
            + d.qfrc_bias[v]
        )

        force = np.clip(force, -MAX_FORCE, MAX_FORCE)
        motor_force = force / gear

        if m.actuator_forcelimited[a]:
            motor_force = np.clip(
                motor_force,
                *m.actuator_forcerange[a]
            )

        command = motor_force / gain

        if m.actuator_ctrllimited[a]:
            command = np.clip(
                command,
                *m.actuator_ctrlrange[a]
            )

        d.ctrl[a] = command


G1DController.__init__ = new_init
G1DController.apply = stable_apply


if __name__ == "__main__":
    main()
