# PROVENANCE (mission M-PACK) : copié depuis rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4
#   deploy/deploy_real/adapter_mujoco.py — adapté pour teleop_min autonome :
#   imports locaux (actuators.py, policy_fastsac.BODY_JOINT_NAMES), scène par défaut
#   scene/rpl_flat_29dof.xml du package, rendu offscreen via imageio (pas de cv2).
# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/adapter_mujoco.py).
# Adapter MuJoCo : PREUVE en simulation du runtime réel. Seul fichier (avec policy_homie)
# à toucher mujoco. Réutilise EXACTEMENT la scène, le modèle et le mécanisme d'actionnement
# de la lane homie des tests M1 validés :
#   - scène 29dof du repo (rpl_terrain_29dof.xml), timestep 0.002 (config homie)
#   - spawn au sol = homie_lane.HomieLane.spawn (délégué au spawner injecté)
#   - actionnement = PD (target-q)*kp - dq*kd écrit via build_rpl_actuator_mapping
#     (mapping PAR NOM validé du repo, qui PROTÈGE les 6 actionneurs de base libre
#     fx..tz présents en ctrl[0:5] dans la scène 29dof — ne JAMAIS écrire ctrl[:29])
import os

import numpy as np

import mujoco

from backend import Backend, G1_NUM_MOTOR
from actuators import build_rpl_actuator_mapping
from policy_fastsac import BODY_JOINT_NAMES

DEFAULT_SCENE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "scene", "rpl_flat_29dof.xml")


class MuJoCoBackend(Backend):
    """Expose l'état MuJoCo (qpos/qvel/IMU) au format lowstate-like et applique les
    commandes du writer via le même mécanisme que la lane homie en sim (PD + mapping
    actionneurs par nom)."""

    name = "mujoco"

    def __init__(self, xml_path: str, sim_dt: float = 0.002, spawner=None, clip_torque: bool = False,
                 render_dir: str = "", render_fps: int = 10):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = float(sim_dt)   # 500 Hz (simulation_dt config homie_lane_43dof.yaml)
        self.sim_dt = float(sim_dt)
        # Capture offscreen optionnelle (frames PNG pour vidéo/figures, ex. test A/B)
        self.render_dir = render_dir
        self._renderer = None
        self._frame_idx = 0
        self._render_every = max(1, int(round(1.0 / (render_fps * sim_dt)))) if render_dir else 0
        self._tick = 0
        if render_dir:
            import os
            os.makedirs(render_dir, exist_ok=True)
            self._renderer = mujoco.Renderer(self.m, height=480, width=640)
        self.clip_torque = bool(clip_torque)  # clip_torque_to_cmd_range (défaut False, config homie)
        # Mapping PAR NOM validé (repo) : 29 joints du contrat -> indices ctrl sûrs
        self.mapping = build_rpl_actuator_mapping(self.m, BODY_JOINT_NAMES)
        self.qposadr = self.mapping.qpos_adr
        self.dofadr = self.mapping.dof_adr
        self.ctrl_idx = self.mapping.ctrl_idx
        self._spawner = spawner
        self.spawned = False
        # Rendu onscreen optionnel (--view) : viewer passif GLFW, caméra qui suit le robot
        self._viewer = None
        self._viewer_cm = None
        self._should_stop = False
        # capteurs IMU si présents dans la scène (gyro/accélero du pelvis)
        self._gyro_adr = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self._acc_adr = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accelerometer")

    def spawn(self) -> None:
        """Spawn au sol identique à la lane homie (HomieLane.spawn via le spawner injecté)."""
        if self._spawner is not None:
            self._spawner(self.m, self.d)
        else:
            raise RuntimeError("MuJoCoBackend.spawn() exige un spawner (policy.lane.spawn)")
        mujoco.mj_forward(self.m, self.d)
        self.spawned = True

    def read_state(self) -> dict:
        d, m = self.d, self.m
        if not self.spawned:
            self.spawn()
        gyro = (d.sensordata[m.sensor_adr[self._gyro_adr]:m.sensor_adr[self._gyro_adr] + 3]
                if self._gyro_adr >= 0 else d.qvel[3:6])
        acc = (d.sensordata[m.sensor_adr[self._acc_adr]:m.sensor_adr[self._acc_adr] + 3]
               if self._acc_adr >= 0 else d.qacc[0:3])
        return {
            "t": float(d.time),
            "base_pos": np.asarray(d.qpos[0:3], dtype=np.float64),
            "base_quat": np.asarray(d.qpos[3:7], dtype=np.float64),   # w,x,y,z
            "base_lin_vel": np.asarray(d.qvel[0:3], dtype=np.float64),
            "base_ang_vel": np.asarray(d.qvel[3:6], dtype=np.float64),  # gyro trame corps
            "imu_quaternion": np.asarray(d.qpos[3:7], dtype=np.float64),
            "imu_gyroscope": np.asarray(gyro, dtype=np.float64),
            "imu_accelerometer": np.asarray(acc, dtype=np.float64),
            "joint_q": np.asarray(d.qpos[self.qposadr], dtype=np.float64),
            "joint_dq": np.asarray(d.qvel[self.dofadr], dtype=np.float64),
            "mode_machine": 0,  # pas de notion de mode_machine en sim (valeur neutre)
        }

    def write_cmd(self, cmd: dict) -> None:
        """§1 : mémorise la commande ; le couple moteur est recalculé à chaque
        mj_step dans advance() (loi moteur kp*(q_des-q)+kd*(dq_des-dq)+tau)."""
        self._last_cmd = cmd

    def _motor_law_tau(self) -> np.ndarray:
        """Loi du driver moteur, appliquée à la pose courante (comme le réel)."""
        cmd = self._last_cmd
        q = self.d.qpos[self.qposadr]
        dq = self.d.qvel[self.dofadr]
        tau = (np.asarray(cmd["kp"], dtype=np.float64) * (np.asarray(cmd["q"], dtype=np.float64) - q)
               + np.asarray(cmd["kd"], dtype=np.float64) * (np.asarray(cmd["dq"], dtype=np.float64) - dq)
               + np.asarray(cmd["tau"], dtype=np.float64))
        if self.clip_torque:
            lo = self.m.actuator_ctrlrange[self.ctrl_idx, 0]
            hi = self.m.actuator_ctrlrange[self.ctrl_idx, 1]
            tau = np.clip(tau, lo, hi)
        return tau

    def advance(self, dt: float) -> None:
        # timestep == dt (0.002) : un mj_step = un tick writer 500 Hz, déterministe
        if getattr(self, "_last_cmd", None) is not None:
            tau = self._motor_law_tau()
            self.d.ctrl[:] = 0.0
            self.d.ctrl[self.ctrl_idx] = tau   # base libre (ctrl 0-5) laissée à 0
        mujoco.mj_step(self.m, self.d)
        self._tick += 1
        if self._renderer is not None and self._tick % self._render_every == 0:
            import imageio.v2 as imageio
            self._renderer.update_scene(self.d)
            img = self._renderer.render()
            imageio.imwrite(f"{self.render_dir}/frame_{self._frame_idx:05d}.png", img)
            self._frame_idx += 1
        if self._viewer is not None:
            if not self._viewer.is_running():
                self._should_stop = True  # fenêtre fermée -> arrêt propre de la run
            else:
                # caméra qui suit le robot (comme run_sim.py)
                self._viewer.cam.lookat[:] = [float(self.d.qpos[0]), float(self.d.qpos[1]),
                                               float(self.d.qpos[2]) + 0.10]
                self._viewer.sync()

    @property
    def should_stop(self) -> bool:
        return self._should_stop

    def enable_view(self) -> None:
        """Active le rendu À L'ÉCRAN (mujoco.viewer passif, GLFW) — option --view."""
        import mujoco.viewer
        self._viewer_cm = mujoco.viewer.launch_passive(self.m, self.d)
        self._viewer = self._viewer_cm.__enter__()
        self._viewer.cam.distance = 2.2
        self._viewer.cam.azimuth = 145.0
        self._viewer.cam.elevation = -18.0
        print("[MUJOCO] --view : rendu onscreen actif (fermer la fenêtre pour arrêter)", flush=True)

    def close(self) -> None:
        if self._viewer_cm is not None:
            try:
                self._viewer_cm.__exit__(None, None, None)
            except Exception:
                pass
            self._viewer_cm = None
            self._viewer = None
