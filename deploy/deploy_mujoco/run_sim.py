#!/usr/bin/env python3
"""
run_sim.py — Point d'entrée modulaire (Merge_global) :
  - Charge la scène métro Rico (ou terrain RPL) et le modèle G1 43 DDL (3 doigts)
  - Exécute la boucle physique à 500 Hz et orchestre locomotion + mains à 50 Hz
"""

import argparse
import os
import sys
import time

try:
    from ros2_sensors import G1ROS2Sensors
except ImportError:
    G1ROS2Sensors = None

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("ORT_NUM_THREADS", "2")

if os.environ.get("PAD_NO_SDL_DUMMY", "0") != "1":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # deploy/deploy_mujoco
DEPLOY_DIR = SCRIPT_DIR
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))  # racine du dépôt

for _path in (SCRIPT_DIR, REPO_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import mujoco
import mujoco.viewer
import numpy as np
import yaml

from legged_gym import LEGGED_GYM_ROOT_DIR
from arbiter import JointArbiter
from controllers.locomotion import LocomotionController
from utils.math_tools import pd_control

# Import paresseux : rclpy/ROS 2 n'est requis QUE si le module mains est actif
# (--only hands/all). En --only locomotion, aucune dépendance ROS n'est chargée.
HandsLeapController = None


def resolve_paths(config_arg: str) -> tuple[str, str, dict]:
    config_file = os.environ.get("PAD_CONFIG", config_arg)
    candidates = [
        config_file,
        os.path.join(DEPLOY_DIR, config_file),
        os.path.join(DEPLOY_DIR, "configs", config_file),
        os.path.join(LEGGED_GYM_ROOT_DIR, "deploy/deploy_mujoco/configs", config_file),
    ]
    config_path = next((p for p in candidates if os.path.exists(p)), None)
    if config_path is None:
        raise FileNotFoundError(f"[SCRIPT] Fichier de config introuvable : {config_file}")

    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

    default_metro_scene = os.path.join(DEPLOY_DIR, "scene/rico_scene_g1_43dof_static.xml")
    pad_scene = os.environ.get("PAD_SCENE", "").strip()
    if pad_scene:
        if not os.path.isabs(pad_scene):
            pad_scene = os.path.join(DEPLOY_DIR, pad_scene)
        if not os.path.exists(pad_scene):
            raise FileNotFoundError(f"[SCRIPT] PAD_SCENE introuvable : {pad_scene}")
        xml_path = pad_scene
    elif os.path.exists(default_metro_scene) and "43dof" in os.path.basename(config_path):
        xml_path = default_metro_scene

    return config_path, xml_path, config


def main() -> None:
    default_cfg = (
        "configs/rpl_lane_43dof.yaml"
        if os.path.exists(os.path.join(DEPLOY_DIR, "configs/rpl_lane_43dof.yaml"))
        else "g1_terrain.yaml"
    )
    parser = argparse.ArgumentParser(description="Simulateur modulaire Unitree G1 43 DDL (Métro Rico)")
    parser.add_argument("config_file", type=str, nargs="?", default=default_cfg, help="Fichier YAML de configuration")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "locomotion", "hands"],
        help="Modules actifs : 'all' (défaut), 'locomotion' ou 'hands'",
    )
    args = parser.parse_args()

    use_loco = args.only in ("all", "locomotion")
    use_hands = args.only in ("all", "hands")

    global HandsLeapController
    if use_hands and HandsLeapController is None:
        try:
            from controllers.hands_leap import HandsLeapController as _HLC
            HandsLeapController = _HLC
        except ImportError as e:
            if args.only == "hands":
                print(f"[SCRIPT] --only hands nécessite ROS 2 Humble : source /opt/ros/humble/setup.bash ({e})", flush=True)
                sys.exit(1)
            print(f"[SCRIPT] ROS 2/Leap indisponible -> mode mains OFF (fallback --only locomotion). ({e})", flush=True)
            print("[SCRIPT] Pour le mode mains : source /opt/ros/humble/setup.bash avant de lancer.", flush=True)
            use_hands = False

    config_path, xml_path, config = resolve_paths(args.config_file)
    print(f"[SCRIPT] Mode   : {args.only}", flush=True)
    print(f"[SCRIPT] Config : {config_path}", flush=True)
    print(f"[SCRIPT] Scène  : {xml_path}", flush=True)

    policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    simulation_dt = float(config["simulation_dt"])
    control_decimation = int(config["control_decimation"])
    kps = np.array(config["kps"], dtype=np.float32)
    kds = np.array(config["kds"], dtype=np.float32)
    default_angles = np.array(config["default_angles"], dtype=np.float32)
    obs_format = config.get("format", "motion")
    clip_torque = bool(config.get("clip_torque_to_cmd_range", False))
    ndof = len(kps)

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt

        # ------------------------------------------------------------------
    # Optional ROS 2 sensor bridge
    # ------------------------------------------------------------------
    ros2_sensors = None

    if os.environ.get("SIM_ROS2_SENSORS", "0") == "1":
        if G1ROS2Sensors is None:
            raise RuntimeError(
                "[ROS2 SENSOR] ros2_sensors.py could not be imported"
            )

        ros2_sensors = G1ROS2Sensors(
            m,
            d,
            lidar_topic=os.environ.get(
                "SIM_MID360_TOPIC",
                "/g1/mid360/points",
            ),
            publish_rate_hz=float(
                os.environ.get("SIM_MID360_RATE", "10.0")
            ),
            horizontal_samples=int(
                os.environ.get("SIM_MID360_H_SAMPLES", "180")
            ),
            vertical_samples=int(camille@pistachamnida:~/Documents/rpl_deploy$ cd ~/Documents/rpl_deploy

sed -n '450,730p' deploy/deploy_mujoco/ros2_sensors.py
        msg.transform.translation.z = float(position[2])

        q_wxyz = self._rotation_matrix_to_quaternion_wxyz(
            rotation
        )

        # ROS geometry_msgs uses xyzw.
        msg.transform.rotation.x = float(q_wxyz[1])
        msg.transform.rotation.y = float(q_wxyz[2])
        msg.transform.rotation.z = float(q_wxyz[3])
        msg.transform.rotation.w = float(q_wxyz[0])

        return msg

    # ------------------------------------------------------------------
    # LiDAR ray generation
    # ------------------------------------------------------------------

    def _robot_geom_ids(self):
        """
        Ids des geoms appartenant au robot : tous les descendants du corps
        'pelvis'. Retourne un tableau vide si 'pelvis' est absent.
        """
        pelvis_id = mujoco.mj_name2id(
            self.m,
            mujoco.mjtObj.mjOBJ_BODY,
            "pelvis",
        )
        if pelvis_id < 0:
            return np.empty(0, dtype=int)

        robot_bodies = set()
        for b in range(self.m.nbody):
            cur = b
            while cur > 0:
                if cur == pelvis_id:
                    robot_bodies.add(b)
                    break
                cur = int(self.m.body_parentid[cur])

        return np.array(
            [g for g in range(self.m.ngeom) if int(self.m.geom_bodyid[g]) in robot_bodies],
            dtype=int,
        )

    def _generate_lidar_points(self):
        """
        Generate a simulated 3D LiDAR cloud.

        Rays are defined in the local `mid360_link` frame:

            +X = forward
            +Y = left
            +Z = up

        Each ray is intersected with the MuJoCo scene.
        """

        mid360_id = mujoco.mj_name2id(
            self.m,
            mujoco.mjtObj.mjOBJ_BODY,
            "mid360_link",
        )

        if mid360_id < 0:
            raise RuntimeError("MuJoCo body 'mid360_link' not found")

        origin_world = self.d.xpos[mid360_id].copy()
        R_world_sensor = self.d.xmat[mid360_id].reshape(3, 3).copy()

        # Horizontal 360° sweep.
        yaw = np.linspace(
            -math.pi,
            math.pi,
            self.horizontal_samples,
            endpoint=False,
        )

        # Vertical field of view, asymétrique dans le repère capteur.
        # Le MID360 est monté tête en bas sur le G1 (roll ~π, voir le XML) :
        # le gabarit capteur -7..+52 couvre donc ~-52..+7 d'élévation monde,
        # ce qui recouvre le champ de head_camera inclinée vers le bas
        # (axe optique à ~-44° d'élévation monde, fovy 58°).
        pitch = np.linspace(
            self.vertical_fov_min,
            self.vertical_fov_max,
            self.vertical_samples,
        )

        # --------------------------------------------------------------
        # Build all rays in sensor coordinates.
        #
        # x = cos(pitch) * cos(yaw)
        # y = cos(pitch) * sin(yaw)
        # z = sin(pitch)
        # --------------------------------------------------------------

        yy, pp = np.meshgrid(yaw, pitch)

        directions_sensor = np.stack(
            [
                np.cos(pp) * np.cos(yy),
                np.cos(pp) * np.sin(yy),
                np.sin(pp),
            ],
            axis=-1,
        ).reshape(-1, 3)

        # Sensor -> world.
        directions_world = (
            directions_sensor @ R_world_sensor.T
        )

        nrays = directions_world.shape[0]

        # MuJoCo's mj_multiRay needs flattened directions.
        ray_vectors = np.asarray(
            directions_world,
            dtype=np.float64,
        ).reshape(-1)

        distances = np.full(
            nrays,
            -1.0,
            dtype=np.float64,
        )

        geom_ids = np.full(
            nrays,
            -1,
            dtype=np.int32,
        )

        geom_group = np.ones(
            mujoco.mjNGROUP,
            dtype=np.uint8,
        )

        # Le MID360 est situe a l'interieur du maillage du torse : sans
        # exclusion, le premier impact de chaque rayon est le robot lui-meme
        # (< 10 cm) et la scene reste invisible. mj_ray ne filtre que par
        # groupe (il ignore contype/conaffinity) : on deplace donc
        # temporairement les geoms du robot vers le dernier groupe, desactive
        # dans le masque, le temps du raycast.
        exclude_group = mujoco.mjNGROUP - 1
        saved_groups = None
        if self.robot_geom_ids.size:
            geom_group[exclude_group] = 0
            saved_groups = self.m.geom_group[self.robot_geom_ids].copy()
            self.m.geom_group[self.robot_geom_ids] = exclude_group

        try:
            mujoco.mj_multiRay(
                self.m,
                self.d,
                origin_world,
                ray_vectors,
                geom_group,
                True,
                -1,
                geom_ids,
                distances,
                None,
                nrays,
                self.max_range,
            )
        finally:
            if saved_groups is not None:
                self.m.geom_group[self.robot_geom_ids] = saved_groups

        if os.environ.get("SIM_MID360_DEBUG", "0") == "1":
            for i in np.where(distances > 0)[0][:3]:
                hit_world = origin_world + directions_world[i] * distances[i]
                print(
                    f"[ROS2 SENSOR][debug] origin={origin_world.round(3)} "
                    f"dir_sensor={directions_sensor[i].round(3)} "
                    f"dist={distances[i]:.3f} hit_world={hit_world.round(3)}",
                    flush=True,
                )

        valid = (
            (distances > 0.05)
            & (distances <= self.max_range)
        )

        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float32)

        # Keep points in the sensor frame.
        points_sensor = (
            directions_sensor[valid]
            * distances[valid, None]
        )

        return points_sensor.astype(np.float32)

    # ------------------------------------------------------------------
    # Public update
    # ------------------------------------------------------------------

    def update(self):
        """
        Called from the MuJoCo simulation loop.

        ROS publishing is throttled independently from the physics loop.
        """

        if not self.ros_ok:
            return

        now = time.monotonic()

        # Caméra RGB-D à son propre rythme (rendu offscreen coûteux),
        # indépendamment du throttle LiDAR.
        if self.cam_ok and (now - self.cam_last_time) >= (1.0 / self.cam_rate_hz):
            self.cam_last_time = now
            try:
                self._publish_camera()
            except Exception as exc:
                self.node.get_logger().error(
                    f"Camera update failed: {exc}", throttle_duration_sec=2.0
                )

        # TF can be published at every simulation iteration.
        # At 500 Hz this would be excessive, so use the LiDAR rate here.
        if now - self.last_publish_time < self.publish_period:
            return

        self.last_publish_time = now

        try:
            self._publish_tf()

            points = self._generate_lidar_points()

            header = self.Header()
            header.stamp = self._stamp()
            header.frame_id = "mid360_link"

            cloud = self.point_cloud2.create_cloud_xyz32(
                header,
                points,
            )

            self.cloud_pub.publish(cloud)

            self.node.get_logger().info(
                f"MID360: {len(points)} points",
                throttle_duration_sec=2.0,
            )

        except Exception as exc:
            self.node.get_logger().error(
                f"Sensor update failed: {exc}"
            )

    def shutdown(self):
        if not self.ros_ok:
            return

        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

        self.node.destroy_node()

        if self.rclpy.ok():
            self.rclpy.shutdown()camille@pistachamnida:~/Documents/rpl_deploy$ 


                os.environ.get("SIM_MID360_V_SAMPLES", "32")
            ),
            vertical_fov_min_deg=float(
                os.environ.get("SIM_MID360_V_FOV_MIN", "-7.0")
            ),
            vertical_fov_max_deg=float(
                os.environ.get("SIM_MID360_V_FOV_MAX", "52.0")
            ),
            max_range=float(
                os.environ.get("SIM_MID360_MAX_RANGE", "40.0")
            ),
        )

        if not ros2_sensors.ros_ok:
            raise RuntimeError(
                "[ROS2 SENSOR] ROS 2 initialisation failed"
            )

    qpos_adr = np.arange(7, 7 + ndof, dtype=int)
    dof_adr = np.arange(6, 6 + ndof, dtype=int)
    rpl_act = None
    body_joint_names = []

    if obs_format == "rpl" and m.njnt > 1 + ndof:
        from rpl_lane import BODY_JOINT_NAMES, STAND
        body_joint_names = list(BODY_JOINT_NAMES)
        if np.allclose(default_angles, 0.0):
            default_angles = STAND.copy()
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in BODY_JOINT_NAMES]
        if any(j < 0 for j in jids):
            raise ValueError(
                "[RPL] Joints du contrat absents du modèle : "
                + str([n for n, j in zip(BODY_JOINT_NAMES, jids) if j < 0])
            )
        qpos_adr = np.array([m.jnt_qposadr[j] for j in jids], dtype=int)
        dof_adr = np.array([m.jnt_dofadr[j] for j in jids], dtype=int)
        rpl_act = np.full(ndof, -1, dtype=int)
        for i, j in enumerate(jids):
            for a in range(m.nu):
                if int(m.actuator_trnid[a, 0]) == j:
                    rpl_act[i] = a
                    break
        print(f"[SCRIPT] Modèle {m.njnt - 1} DDL > {ndof} : remapping par nom des {ndof} joints corps.", flush=True)
    else:
        body_joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i + 1) or "" for i in range(ndof)]

    # Indexation des 14 actionneurs des doigts Dex3-1 (*_hand_*)
    hand_actuators = []
    for j in range(m.njnt):
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if "_hand_" in jname:
            v_adr = int(m.jnt_dofadr[j])
            m.dof_damping[v_adr] = max(float(m.dof_damping[v_adr]), 0.025)

    for act_id in range(m.nu):
        jnt_id = int(m.actuator_trnid[act_id, 0])
        if jnt_id < 0:
            continue
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jnt_id) or ""
        if "_hand_" in jname:
            is_pos_servo = (
                m.actuator_biastype[act_id] == mujoco.mjtBias.mjBIAS_AFFINE
                and m.actuator_gainprm[act_id, 0] > 0.0
            )
            hand_actuators.append(
                (act_id, jname, int(m.jnt_qposadr[jnt_id]), int(m.jnt_dofadr[jnt_id]), is_pos_servo)
            )
    print(f"[SCRIPT] {len(hand_actuators)} actionneurs de doigts Dex3-1 indexés.", flush=True)

    # Verrouillage des bras par défaut dès que le module mains est actif (supprime les gestes parasites RL)
    arbiter = JointArbiter(m, default_angles, body_joint_names, lock_arms_for_manip=use_hands)
    loco = LocomotionController(m, d, config, policy_path, xml_path, DEPLOY_DIR) if use_loco else None
    hands = HandsLeapController(m) if use_hands else None

    # En mode manipulation (bras verrouillés), la locomotion est verrouillée :
    # le robot reste en stance sur place, seul l'accroupissement (flèches haut/bas) est actif.
    if loco is not None:
        loco.manip_lock = arbiter.lock_arms_for_manip
        # En mode manipulation, masque les bras dans l'obs de la policy (bassin droit)
        if getattr(loco, "rpl_lane", None) is not None:
            loco.rpl_lane.mask_arms_obs = arbiter.lock_arms_for_manip

    # PAD_MANIP_LOCK=1 : force le mode manipulation (bras verrouillés + stance seule +
    # crouch L/M/↑/↓ actifs) même sans module mains — utile pour tester sans manette
    # ni Leap (avec PAD_ALLOW_NO_PAD=1).
    if os.environ.get("PAD_MANIP_LOCK", "0") == "1":
        arbiter.lock_arms_for_manip = True
        if loco is not None:
            loco.manip_lock = True
            if getattr(loco, "rpl_lane", None) is not None:
                loco.rpl_lane.mask_arms_obs = True
        print("[SCRIPT] PAD_MANIP_LOCK=1 : mode manipulation forcé (stance seule + accroupissement)", flush=True)

    fixed_root_qpos = None
    if loco is None:
        _sxy = os.environ.get("PAD_SPAWN_XY", "").strip()
        if _sxy:
            spawn_xy = [float(v) for v in _sxy.split(",")]
        elif "rico_scene" in os.path.basename(xml_path):
            spawn_xy = [32.0, 0.0]
        else:
            spawn_xy = list(config.get("spawn_xy", [0.0, 0.0]))
        spawn_z = float(config.get("spawn_z", 0.78))
        d.qpos[0:7] = (spawn_xy[0], spawn_xy[1], spawn_z, 1.0, 0.0, 0.0, 0.0)
        d.qpos[qpos_adr] = default_angles
        for idx_in_body, target_val in arbiter.arm_indices:
            d.qpos[qpos_adr[idx_in_body]] = target_val
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        fixed_root_qpos = d.qpos[0:7].copy()
        print(f"[SCRIPT] Mode mains seules : robot posé à xy={spawn_xy}, z={spawn_z}", flush=True)

    # Proxy de manette : permet de simuler des boutons manette au clavier
    # (touches non réservées par le viewer MuJoCo, qui prend F1-F5 et C) pour
    # tester sans manette. L = bouton Y (3, crouch -), M = bouton LB (4, crouch +).
    # Codes GLFW : lettres = ASCII majuscule (GLFW_KEY_L=76, GLFW_KEY_M=77).
    KEY_TO_BTN = {ord("L"): 3, ord("M"): 4}

    class _PadProxy:
        def __init__(self, pad):
            self._pad = pad
            self.virtual_buttons: set[int] = set()

        def __getattr__(self, name):
            return getattr(self._pad, name)

        def get_numbuttons(self):
            return max(int(self._pad.get_numbuttons()), 11)

        def get_button(self, i):
            if i in self.virtual_buttons:
                return True
            return bool(self._pad.get_button(i)) if i < self._pad.get_numbuttons() else False

    pad_proxy = None
    if loco is not None:
        pad_proxy = _PadProxy(loco.pad)
        loco.pad = pad_proxy

    def on_key(keycode: int) -> None:
        if pad_proxy is not None and keycode in KEY_TO_BTN:
            pad_proxy.virtual_buttons.add(KEY_TO_BTN[keycode])  # relâché au prochain tick
            return
        if keycode in (ord("B"), ord("b")):
            arbiter.lock_arms_for_manip = not arbiter.lock_arms_for_manip
            etat = "VERROUILLÉS (posture manipulation)" if arbiter.lock_arms_for_manip else "LIBÉRÉS (policy RL)"
            print(f"\n[BRAS] Épaules/coudes : {etat}", flush=True)
            if loco is not None:
                loco.manip_lock = arbiter.lock_arms_for_manip
                if getattr(loco, "rpl_lane", None) is not None:
                    loco.rpl_lane.mask_arms_obs = arbiter.lock_arms_for_manip
                print(f"[MANIP] Verrou locomotion : {'ON (stance seule + accroupissement)' if loco.manip_lock else 'OFF'}", flush=True)
        elif keycode == 265 and loco is not None:  # flèche haut (GLFW_KEY_UP)
            loco.nudge_height(+0.02)
        elif keycode == 264 and loco is not None:  # flèche bas (GLFW_KEY_DOWN)
            loco.nudge_height(-0.02)
        elif hands is not None:
            hands.on_key(keycode)

    counter = 0
    try:
        with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
            viewer.cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]) + 0.10]
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 145.0
            viewer.cam.elevation = -18.0

            print("[SCRIPT] Simulation prête. Fermer la fenêtre ou appuyer sur Start pour arrêter.", flush=True)
            print("[SCRIPT] Touches : B = verrou bras (mode manip : stance seule, ↑/↓ ou L/M = accroupissement), W = poignets Leap, O/F/N = calibration", flush=True)
            print("[SCRIPT] L/M simulent les boutons manette Y/LB (crouch -/+), utiles sans manette (PAD_ALLOW_NO_PAD=1)", flush=True)
            while viewer.is_running():
                step_start = time.time()

                if fixed_root_qpos is not None:
                    d.qpos[0:7] = fixed_root_qpos
                    d.qvel[0:6] = 0.0

                tau = pd_control(arbiter.body_target, d.qpos[qpos_adr], kps, np.zeros_like(kds), d.qvel[dof_adr], kds)
                if clip_torque:
                    tau = np.clip(tau, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])

                d.ctrl[:] = 0.0
                if obs_format == "rpl" and rpl_act is not None:
                    ok = rpl_act >= 0
                    d.ctrl[rpl_act[ok]] = tau[ok]
                elif m.nu > tau.shape[0]:
                    d.ctrl[: tau.shape[0]] = tau
                else:
                    d.ctrl[:] = tau

                # Gains PD doigts renforcés (0.35 / 0.008) pour une fermeture/ouverture instantanée
                for act_id, jname, q_adr, v_adr, is_pos_servo in hand_actuators:
                    q_des = arbiter.hand_targets[jname]
                    if is_pos_servo:
                        d.ctrl[act_id] = q_des
                    else:
                        tau_h = 0.35 * (q_des - d.qpos[q_adr]) - 0.008 * d.qvel[v_adr]
                        c_low, c_high = m.actuator_ctrlrange[act_id]
                        if c_low < c_high:
                            tau_h = float(np.clip(tau_h, c_low, c_high))
                        d.ctrl[act_id] = tau_h

                prev_x, prev_y = float(d.qpos[0]), float(d.qpos[1])
                mujoco.mj_step(m, d)

                if ros2_sensors is not None:
                    ros2_sensors.update()

                viewer.cam.lookat[0] += float(d.qpos[0]) - prev_x
                viewer.cam.lookat[1] += float(d.qpos[1]) - prev_y

                counter += 1
                if counter % control_decimation == 0:
                    if loco is not None:
                        body_cmd = loco.step(counter)
                        arbiter.update_locomotion(body_cmd)
                        if loco.quit_requested:
                            break
                        # un appui clavier (L/M) ne dure qu'un tick de policy -> edge unique
                        if pad_proxy is not None:
                            pad_proxy.virtual_buttons.clear()

                    if hands is not None:
                        log_now = (counter % (control_decimation * 50) == 0)
                        wrist_ov, finger_tgt = hands.step(log=log_now)
                        arbiter.update_hands(wrist_ov, finger_tgt)

                viewer.sync()

                time_until_next_step = m.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
    finally:
        print("\n[SCRIPT] Arrêt propre de la simulation...", flush=True)
        if loco is not None:
            loco.close()
        if hands is not None:
            hands.close()
        if ros2_sensors is not None:
            ros2_sensors.shutdown()


if __name__ == "__main__":
    main()