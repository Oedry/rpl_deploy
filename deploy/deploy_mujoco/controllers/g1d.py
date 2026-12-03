"""Commande en couple, indexée par nom, de la base, de la colonne, des bras (posture fixe) et des pinces en simulation.

Pas de téléop ici : le test poignets + pinces au Leap est dans `deploy/g1d_mains`.
"""

import mujoco as mj
import numpy as np

from controllers.g1d_math import ARM, SIDES, height_targets, wheel_targets


class G1DController:
    def __init__(self, m, d, manifest, cfg):
        self.m, self.d, self.cfg = m, d, cfg
        self.info = manifest["joints"]
        self.radius = manifest["wheel_radius"]
        self.track = manifest["track"]
        self.idx = {}
        self.target = {}
        self.goal = {}
        self.wheels = ("Left_Wheel_Joint", "Right_Wheel_Joint")
        self.lift = ("LZ_mt_Joint", "LZ_it_Joint")
        self.arm = {}
        for name, info in self.info.items():
            j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            if j < 0:
                raise ValueError(f"joint absent {name}")
            if "actuator" not in info:
                continue
            a = mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, info["actuator"])
            if a < 0 or int(m.actuator_trnid[a, 0]) != j:
                raise ValueError(f"actionneur incohérent {name}")
            self.idx[name] = (j, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), a)
            if name not in self.wheels:
                self.target[name] = self.goal[name] = 0.0
        self.torso = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "torso_link")
        self.base = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "AGV_link")
        self.gripper = all(f"{s}_dex1_finger_joint_{k}" in self.idx for s in SIDES for k in (1, 2))
        self.height = float(np.clip(cfg["height_initial"], 0, 0.42))
        self.cmd = np.zeros(2)
        for s in SIDES:
            self.arm[s] = [f"{s}_{n}_joint" for n in ARM]
            for n, name in zip(ARM, self.arm[s]):
                self.goal[name] = float(cfg["initial_arm"][n]) * (
                    -1 if s == "right" and n == "shoulder_roll" else 1
                )
        for name, val in zip(self.lift, height_targets(self.height)):
            self.goal[name] = val
        if self.gripper:
            for side in SIDES:
                for k in (1, 2):
                    name = f"{side}_dex1_finger_joint_{k}"
                    self.goal[name] = self.info[name]["range"][1]
        for name in self.goal:
            lo, hi = self.info[name]["range"]
            self.goal[name] = self.target[name] = float(np.clip(self.goal[name], lo, hi))
            d.qpos[self.idx[name][1]] = self.target[name]
        # Lift motors: native velocity-dependent actuator force. With implicitfast,
        # MuJoCo accounts for this damping in its velocity integration.
        self.lift_kv = 600.0  # N s/m; simulation tuning, not a hardware parameter
        self.lift_kp = 3000.0  # N/m
        # Bounded integral on position error, learned at settled setpoints only.
        # Simulation tuning; no change to physical effort or joint limits.
        self.lift_ki = 2000.0  # N/(m s)
        self.lift_i_max = 60.0  # N
        self.lift_i = {name: 0.0 for name in self.lift}
        for name in self.lift:
            j, q, v, a = self.idx[name]
            if (
                m.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT
                or m.actuator_trnid[a, 0] != j
                or m.actuator_dyntype[a] != mj.mjtDyn.mjDYN_NONE
                or m.actuator_gaintype[a] != mj.mjtGain.mjGAIN_FIXED
                or m.actuator_biastype[a] != mj.mjtBias.mjBIAS_NONE
                or not np.isclose(m.actuator_gear[a, 0], 1.0)
                or not np.isclose(m.actuator_gainprm[a, 0], 1.0)
                or not m.actuator_forcelimited[a]
            ):
                raise ValueError(f"Actionneur de levage incompatible: {name}")
            m.actuator_biastype[a] = int(mj.mjtBias.mjBIAS_AFFINE)
            m.actuator_biasprm[a, :] = 0.0
            m.actuator_biasprm[a, 2] = -self.lift_kv
        if self.gripper:
            self.grip_kp = 400.0
            self.grip_kd = 12.0
            for side in SIDES:
                for k in (1, 2):
                    name = f"{side}_dex1_finger_joint_{k}"
                    a = self.idx[name][3]
                    m.actuator_biastype[a] = int(mj.mjtBias.mjBIAS_AFFINE)
                    m.actuator_biasprm[a, :] = 0.0
                    m.actuator_biasprm[a, 2] = -self.grip_kd
        mj.mj_forward(m, d)
        print("[Lift V5] Amortissement moteur natif + compensation du biais + integrale bornee", flush=True)

    def base_command(self, v, w, dt, immediate=False):
        goal = np.clip(
            [v, w],
            [-self.cfg["max_forward"], -self.cfg["max_yaw"]],
            [self.cfg["max_forward"], self.cfg["max_yaw"]],
        )
        step = np.array([self.cfg["forward_accel"], self.cfg["yaw_accel"]]) * dt
        self.cmd = goal if immediate else self.cmd + np.clip(goal - self.cmd, -step, step)

    def height_command(self, delta):
        self.height = float(np.clip(self.height + delta, 0, 0.42))
        for name, val in zip(self.lift, height_targets(self.height)):
            self.goal[name] = val

    def gripper_command(self, side, closure):
        # q=0 corresponds to closed, increasing q opens both opposing jaws.
        # 5 mm minimum per jaw avoids the overlapping convex collision hulls.
        for k in (1, 2):
            name = f"{side}_dex1_finger_joint_{k}"
            lo, hi = self.info[name]["range"]
            lo = max(lo, 0.005)
            self.goal[name] = float(hi - (hi - lo) * np.clip(closure, 0.0, 1.0))

    def apply(self, dt):
        d = self.d
        d.ctrl[:] = 0
        wt = wheel_targets(*self.cmd, self.radius, self.track)
        for name, w in zip(self.wheels, wt):
            j, q, v, a = self.idx[name]
            limit = self.info[name]["effort"]
            w = np.clip(w, -self.info[name]["velocity"], self.info[name]["velocity"])
            d.ctrl[a] = np.clip(self.cfg["wheel_kv"] * (w - d.qvel[v]), -limit, limit)
        for name in self.goal:
            j, q, v, a = self.idx[name]
            info = self.info[name]
            lo, hi = info["range"]
            vmax = info["velocity"]
            effort = info["effort"]
            target = np.clip(self.goal[name], lo, hi)
            # More conservative command slew than mechanical limit for upper body.
            # Vitesse de rampe : colonne 0,05 m/s ; mâchoires Dex1 0,2 m/s (URDF, en mètres) ; doigts Dex2/5 3 rad/s ;
            # autres articulations 1,8 rad/s. Toujours plafonnée par la vitesse de l'URDF.
            if name in self.lift:
                rate = 0.05
            elif "_dex1_finger_joint_" in name:
                rate = 0.2
            elif name.split("_")[1].isdigit():
                rate = 3.0
            else:
                rate = 1.8
            rate = min(vmax, rate)
            self.target[name] += float(np.clip(target - self.target[name], -rate * dt, rate * dt))
            if name in self.lift:
                # Speed reference bounded by the URDF, without the previous
                # discontinuous cutoff to zero force during overspeed.
                error = float(self.target[name] - d.qpos[q])
                vref = float(np.clip(self.lift_kp / self.lift_kv * error, -vmax, vmax))
                bias = float(d.qfrc_bias[v])
                integral = self.lift_i[name]
                raw = bias + self.lift_kv * vref + integral
                # Anti-windup: integrate only near a fixed target, away from
                # mechanical stops, and while motor/command are unsaturated.
                if (
                    abs(self.goal[name] - self.target[name]) < 1e-7
                    and abs(error) < 0.025
                    and abs(d.qvel[v]) < 0.04
                    and abs(self.lift_kp * error) < self.lift_kv * vmax
                    and lo + 0.0005 < d.qpos[q] < hi - 0.0005
                    and abs(raw) < effort - 1.0
                    and abs(d.actuator_force[a]) < effort - 1.0
                ):
                    integral = float(
                        np.clip(integral + self.lift_ki * error * dt, -self.lift_i_max, self.lift_i_max)
                    )
                # Prevent a stored offset from continuing to push into a stop.
                if (d.qpos[q] >= hi - 0.0005 and integral > 0) or (d.qpos[q] <= lo + 0.0005 and integral < 0):
                    integral = 0.0
                self.lift_i[name] = integral
                # Actual motor force = ctrl - kv*qvel, clipped by MJCF forcerange.
                d.ctrl[a] = np.clip(bias + self.lift_kv * vref + integral, -effort, effort)
                continue
            elif "_dex1_finger_joint_" in name:
                # Native damping, effort limited by official URDF.
                d.ctrl[a] = np.clip(
                    self.grip_kp * (self.target[name] - d.qpos[q]) + d.qfrc_bias[v], -effort, effort
                )
                continue
            elif name.split("_")[1].isdigit():
                kp, kd = 1.5, 0.035
            elif "wrist_" in name:
                kp, kd = 18.0, 1.0
            else:
                kp, kd = 65.0, 4.0
            torque = kp * (self.target[name] - d.qpos[q]) - kd * d.qvel[v] + d.qfrc_bias[v]
            # Mechanical velocity limit is applied to target; braking also limits overspeed tendency.
            if d.qvel[v] > vmax:
                torque = min(torque, 0.0)
            if d.qvel[v] < -vmax:
                torque = max(torque, 0.0)
            d.ctrl[a] = np.clip(torque, -effort, effort)
