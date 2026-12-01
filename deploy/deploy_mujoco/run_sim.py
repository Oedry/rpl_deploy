#!/usr/bin/env python3
"""
run_sim.py — Point d'entrée modulaire (Merge_global) :
  - Charge la scène métro Rico (ou terrain RPL) et le modèle G1 43 DDL (3 doigts)
  - Orchestre locomotion RL + bras IA webcam (manip_bras) + mains Leap Motion (hands_leap)
  - Touche B : bascule entre mode mobile (+ balancier RL) et mode stationnaire (+ bras IA + mains Leap)
"""

import argparse
import os
import sys
import time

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

# Imports paresseux : rclpy/ROS 2 n'est requis que si hands ou arms est actif
HandsLeapController = None
ManipBrasController = None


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
        choices=["all", "locomotion", "hands", "arms"],
        help="Modules actifs : 'all' (défaut), 'locomotion', 'hands' ou 'arms'",
    )
    parser.add_argument(
        "--no-view",
        action="store_true",
        help="headless : pas de fenêtre MuJoCo (la vue par défaut OUVRE la fenêtre viewer)",
    )
    args = parser.parse_args()

    use_loco = args.only in ("all", "locomotion")
    use_hands = args.only in ("all", "hands")
    use_arms = args.only in ("all", "arms")

    global HandsLeapController, ManipBrasController
    if use_hands and HandsLeapController is None:
        try:
            from controllers.hands_leap import HandsLeapController as _HLC
            HandsLeapController = _HLC
        except ImportError as e:
            if args.only == "hands":
                print(f"[SCRIPT] --only hands nécessite ROS 2 Humble : source /opt/ros/humble/setup.zsh ({e})", flush=True)
                sys.exit(1)
            print(f"[SCRIPT] ROS 2/Leap indisponible -> mode mains OFF ({e})", flush=True)
            use_hands = False

    if use_arms and ManipBrasController is None:
        try:
            from controllers.manip_bras import ManipBrasController as _MBC
            ManipBrasController = _MBC
        except ImportError as e:
            if args.only == "arms":
                print(f"[SCRIPT] --only arms nécessite ROS 2 Humble : source /opt/ros/humble/setup.zsh ({e})", flush=True)
                sys.exit(1)
            print(f"[SCRIPT] ROS 2/Bras webcam indisponible -> mode bras IA OFF ({e})", flush=True)
            use_arms = False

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

    qpos_adr = np.arange(7, 7 + ndof, dtype=int)
    dof_adr = np.arange(6, 6 + ndof, dtype=int)
    rpl_mapping = None
    body_joint_names = []

    if obs_format == "rpl":
        # M4.0 : mapping PAR NOM pour tout format rpl (29 comme 43 dof). L'ancien
        # code ne construisait rpl_act que si m.njnt > 1 + ndof (43 dof) et tombait
        # sinon sur l'écriture positionnelle ctrl[:29] — qui vise les six
        # actionneurs de base libre fx..tz (indices 0-5, forces non bornées) :
        # cause n°1 des chutes (REPORT_STABILITY_INVESTIGATION.md §1).
        from rpl_actuators import RplMappingError, build_rpl_actuator_mapping
        from rpl_lane import BODY_JOINT_NAMES, STAND
        body_joint_names = list(BODY_JOINT_NAMES)
        if np.allclose(default_angles, 0.0):
            default_angles = STAND.copy()
        try:
            rpl_mapping = build_rpl_actuator_mapping(m, BODY_JOINT_NAMES)
        except RplMappingError as exc:
            raise SystemExit(str(exc)) from exc
        qpos_adr = rpl_mapping.qpos_adr
        dof_adr = rpl_mapping.dof_adr
        print(
            f"[RPL-ACT] Mapping par nom : {len(BODY_JOINT_NAMES)} joints corps -> ctrl "
            f"{sorted(rpl_mapping.ctrl_idx.tolist())[:3]}..{sorted(rpl_mapping.ctrl_idx.tolist())[-3:]} ; "
            f"{len(rpl_mapping.base_actuator_ids)} actionneurs de base libre protégés "
            f"{rpl_mapping.base_actuator_ids} (nu={m.nu}).",
            flush=True,
        )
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

    # Mode manipulation actif au démarrage si mains ou bras IA sont actifs
    start_in_manip = use_hands or use_arms
    arbiter = JointArbiter(m, default_angles, body_joint_names, lock_arms_for_manip=start_in_manip)
    loco = LocomotionController(m, d, config, policy_path, xml_path, DEPLOY_DIR) if use_loco else None
    arms = ManipBrasController(m) if use_arms else None
    hands = HandsLeapController(m) if use_hands else None

    if loco is not None:
        loco.manip_lock = arbiter.lock_arms_for_manip
        if getattr(loco, "rpl_lane", None) is not None:
            loco.rpl_lane.mask_arms_obs = arbiter.lock_arms_for_manip

    if os.environ.get("PAD_MANIP_LOCK", "0") == "1":
        arbiter.lock_arms_for_manip = True
        if loco is not None:
            loco.manip_lock = True
            if getattr(loco, "rpl_lane", None) is not None:
                loco.rpl_lane.mask_arms_obs = True
        print("[SCRIPT] PAD_MANIP_LOCK=1 : mode manipulation forcé (stance seule + accroupissement)", flush=True)

    # --- M4.1 : pont de commande autonome optionnel (PAD_CMD_BRIDGE=1), OFF par défaut.
    # Mailbox thread-safe + arbitrage manuel/autonome + watchdog : le callback ROS
    # n'écrit jamais target_cmd (le thread simulateur consomme un snapshot à 50 Hz).
    cmd_bridge = None
    if loco is not None and os.environ.get("PAD_CMD_BRIDGE", "0") == "1":
        try:
            sys.path.insert(0, os.path.join(REPO_ROOT, "integration", "ros2"))
            from m4_cmd_bridge import M4CmdBridge

            cmd_bridge = M4CmdBridge()
            loco.set_autonomous_source(cmd_bridge)
            print("[SCRIPT] Pont de commande M4 activé (PAD_CMD_BRIDGE=1).", flush=True)
        except Exception as exc:
            cmd_bridge = None
            print(f"[SCRIPT] Pont de commande M4 NON activé : {exc!r}", flush=True)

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
        for jname, (idx_in_body, _) in arbiter.arm_index_by_name.items():
            d.qpos[qpos_adr[idx_in_body]] = arbiter.arm_targets[jname]
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        fixed_root_qpos = d.qpos[0:7].copy()
        print(f"[SCRIPT] Mode sans locomotion : robot posé à xy={spawn_xy}, z={spawn_z}", flush=True)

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
            pad_proxy.virtual_buttons.add(KEY_TO_BTN[keycode])
            return
        if keycode in (ord("B"), ord("b")):
            arbiter.lock_arms_for_manip = not arbiter.lock_arms_for_manip
            if arbiter.lock_arms_for_manip:
                print("\n[MODE] MANIPULATION (B ON) : Stationnaire + Bras IA (épaules/coudes) + Mains Leap Motion (poignets/doigts)", flush=True)
            else:
                print("\n[MODE] MOBILE (B OFF) : Locomotion manette + Balancier naturel des bras/poignets (policy RL)", flush=True)
            if loco is not None:
                loco.manip_lock = arbiter.lock_arms_for_manip
                if getattr(loco, "rpl_lane", None) is not None:
                    loco.rpl_lane.mask_arms_obs = arbiter.lock_arms_for_manip
        elif keycode == 265 and loco is not None:  # flèche haut
            loco.nudge_height(+0.02)
        elif keycode == 264 and loco is not None:  # flèche bas
            loco.nudge_height(-0.02)
        elif keycode in (ord("A"), ord("a"), ord("Q"), ord("q")) and arms is not None:
            arms.on_key(keycode)
        elif hands is not None:
            hands.on_key(keycode)

    # --- M3 : pont ROS 2 optionnel (PAD_ROS2_BRIDGE=1), désactivé par défaut.
    # Le pont ne lit que des COPIES de l'état (jamais MjData en concurrent) :
    # la boucle physique reste propriétaire. Aucune dépendance ROS si OFF.
    ros_bridge = None
    if os.environ.get("PAD_ROS2_BRIDGE", "0") == "1":
        try:
            sys.path.insert(0, os.path.join(REPO_ROOT, "integration", "ros2"))
            from m3_bridge import M3RosBridge

            ros_bridge = M3RosBridge(m, d, xml_path)
            print("[SCRIPT] Pont ROS 2 M3 activé (PAD_ROS2_BRIDGE=1).", flush=True)
        except Exception as exc:
            ros_bridge = None
            print(f"[SCRIPT] Pont ROS 2 M3 NON activé : {exc!r}", flush=True)

    counter = 0
    try:
        if args.no_view:
            import contextlib
            import types

            class _HeadlessViewer:
                """Viewer factice pour --no-view : boucle sans fenêtre MuJoCo."""

                def __init__(self):
                    self.cam = types.SimpleNamespace(
                        lookat=np.zeros(3), distance=2.2, azimuth=145.0, elevation=-18.0)

                def is_running(self):
                    return True

                def sync(self):
                    pass

            viewer_cm = contextlib.nullcontext(_HeadlessViewer())
            print("[SCRIPT] Mode --no-view : pas de fenêtre (headless).", flush=True)
        else:
            viewer_cm = mujoco.viewer.launch_passive(m, d, key_callback=on_key)
        with viewer_cm as viewer:
            viewer.cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]) + 0.10]
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 145.0
            viewer.cam.elevation = -18.0

            print("[SCRIPT] Simulation prête. Fermer la fenêtre ou appuyer sur Start pour arrêter.", flush=True)
            print("[SCRIPT] Touches : B = bascule Mobile (RL) <-> Stationnaire (Bras IA + Mains Leap) | ↑/↓ ou L/M = accroupissement", flush=True)
            print("[SCRIPT] Calibration : Q = bras bas (0°) | A = bras haut (+45°) | O/F/N = mains/poignets | W = poignets Leap", flush=True)
            while viewer.is_running():
                step_start = time.time()

                if fixed_root_qpos is not None:
                    d.qpos[0:7] = fixed_root_qpos
                    d.qvel[0:6] = 0.0

                # Gains PD avec blend RPL<->Homie pendant un pas de côté (lane side)
                if loco is not None:
                    kps_now, kds_now = loco.kps_kds()
                else:
                    kps_now, kds_now = kps, kds
                tau = pd_control(arbiter.body_target, d.qpos[qpos_adr], kps_now, np.zeros_like(kds_now), d.qvel[dof_adr], kds_now)
                if clip_torque:
                    tau = np.clip(tau, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])

                d.ctrl[:] = 0.0
                if rpl_mapping is not None:
                    # Écriture aux indices ctrl validés uniquement (base libre protégée).
                    rpl_mapping.apply(d, tau)
                elif m.nu > tau.shape[0]:
                    d.ctrl[: tau.shape[0]] = tau
                else:
                    d.ctrl[:] = tau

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

                if ros_bridge is not None:
                    ros_bridge.tick(m, d)

                viewer.cam.lookat[0] += float(d.qpos[0]) - prev_x
                viewer.cam.lookat[1] += float(d.qpos[1]) - prev_y

                counter += 1
                if counter % control_decimation == 0:
                    log_now = (counter % (control_decimation * 50) == 0)

                    if loco is not None:
                        body_cmd = loco.step(counter)
                        arbiter.update_locomotion(body_cmd)
                        if loco.quit_requested:
                            break
                        if pad_proxy is not None:
                            pad_proxy.virtual_buttons.clear()

                    if arms is not None:
                        arm_tgt = arms.step(log=log_now)
                        arbiter.update_arms(arm_tgt)

                    if hands is not None:
                        wrist_ov, finger_tgt = hands.step(log=log_now)
                        arbiter.update_hands(wrist_ov, finger_tgt)

                viewer.sync()

                time_until_next_step = m.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
    finally:
        print("\n[SCRIPT] Arrêt propre de la simulation...", flush=True)
        # M4 d'abord : le pont de commande peut avoir initialisé rclpy (le pont M3
        # doit alors s'arrêter avant la désinitialisation du contexte).
        if cmd_bridge is not None:
            cmd_bridge.close()
        if ros_bridge is not None:
            ros_bridge.close()
        if loco is not None:
            loco.close()
        if hands is not None:
            hands.close()
        if arms is not None:
            arms.close()


if __name__ == "__main__":
    main()