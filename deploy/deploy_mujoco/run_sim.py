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
            vertical_samples=int(
                os.environ.get("SIM_MID360_V_SAMPLES", "48")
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

    if obs_format == "fastsac":
        # fastsac : mapping actionneurs PAR NOM TOUJOURS (même pour un modèle 29 DDL),
        # via build_rpl_actuator_mapping qui protège les actionneurs de base libre
        # fx..tz. La pose par défaut fastsac vient du YAML (jamais de STAND RPL).
        from rpl_lane import BODY_JOINT_NAMES
        from rpl_actuators import build_rpl_actuator_mapping
        body_joint_names = list(BODY_JOINT_NAMES)
        _fmap = build_rpl_actuator_mapping(m, BODY_JOINT_NAMES)
        qpos_adr = _fmap.qpos_adr
        dof_adr = _fmap.dof_adr
        rpl_act = _fmap.ctrl_idx
        print(f"[SCRIPT] fastsac : mapping par nom de {ndof} joints corps "
              f"({len(_fmap.base_actuator_ids)} actionneurs de base libre protégés).", flush=True)
    elif obs_format == "rpl" and m.njnt > 1 + ndof:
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
    arbiter = JointArbiter(m, default_angles, body_joint_names, lock_arms_for_manip=False)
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

    # Téléopération web (opt-in : TELEOP_ROS=1) : /g1/cmd_vel alimente la manette du
    # contrôleur tant que l'interface web publie (watchdog 0,5 s), sinon manette locale.
    teleop_src = None
    if loco is not None and os.environ.get("TELEOP_ROS", "0") == "1":
        sys.path.insert(0, os.path.join(REPO_ROOT, "deploy", "teleop_common"))
        from teleop_cmd_source import TeleopCmdSource
        from controllers.locomotion import AX_L2, AX_LX, AX_LY, AX_RX, DEADZONE
        from controllers.teleop_pad import RosTwistPad
        teleop_src = TeleopCmdSource.start()
        if teleop_src is not None:
            loco.pad = RosTwistPad(loco.pad, teleop_src, loco.max_cmd, DEADZONE,
                                   AX_LX, AX_LY, AX_RX, AX_L2)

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
    # Expérimental (mesure RTF) : SIM_VIEWER_SYNC_POLICY=1 -> viewer.sync() une seule
    # fois par tick policy (50 Hz) au lieu de chaque pas physique (500 Hz). Quantifie
    # le coût du rendu dans la lenteur de simulation. Aucun effet si la variable absente.
    viewer_sync_policy_only = os.environ.get("SIM_VIEWER_SYNC_POLICY", "0") == "1"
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
                if obs_format in ("rpl", "fastsac") and rpl_act is not None:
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

                if not viewer_sync_policy_only or counter % control_decimation == 0:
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