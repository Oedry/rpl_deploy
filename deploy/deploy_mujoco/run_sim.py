#!/usr/bin/env python3
"""
run_sim.py — Point d'entrée modulaire unifié (Locomotion + Bras + Mains simultanés) :
  - Charge systématiquement la scène métro Rico (ou le modèle G1-D / Dex1 configuré)
  - Fonctionne avec ou sans manette physique (émulation joystick virtuel + repli clavier)
  - Fusionne en permanence déplacement et manipulation (plus de bascule mobile/neutre)
"""

import argparse
import glob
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

HandsLeapController = None
ManipBrasController = None


class _VirtualJoystick:
    """Joystick virtuel compatible pygame permettant de lancer la simulation sans manette physique."""

    def __init__(self, device_id: int = 0):
        self._id = int(device_id)
        self._initialized = True

    def init(self) -> None:
        self._initialized = True

    def quit(self) -> None:
        self._initialized = False

    def get_init(self) -> bool:
        return self._initialized

    def get_id(self) -> int:
        return self._id

    def get_instance_id(self) -> int:
        return self._id

    def get_guid(self) -> str:
        return "00000000000000000000000000000000"

    def get_name(self) -> str:
        return "Clavier Virtuel (Sans Manette)"

    def get_power_level(self) -> str:
        return "wired"

    def get_numaxes(self) -> int:
        return 6

    def get_axis(self, axis_number: int) -> float:
        return 0.0

    def get_numballs(self) -> int:
        return 0

    def get_ball(self, ball_number: int) -> tuple[float, float]:
        return (0.0, 0.0)

    def get_numbuttons(self) -> int:
        return 12

    def get_button(self, button_number: int) -> bool:
        return False

    def get_numhats(self) -> int:
        return 1

    def get_hat(self, hat_number: int) -> tuple[int, int]:
        return (0, 0)


def _ensure_virtual_gamepad_if_needed() -> bool:
    """Injecte un joystick virtuel dans pygame si aucune manette physique n'est connectée."""
    try:
        import pygame
        if not pygame.get_init():
            pygame.init()
        if not pygame.joystick.get_init():
            pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            pygame.joystick.get_count = lambda: 1  # type: ignore[assignment]
            pygame.joystick.Joystick = lambda device_id=0: _VirtualJoystick(device_id)  # type: ignore[assignment]
            print("[SCRIPT] Aucune manette détectée -> émulation manette virtuelle activée.", flush=True)
            return True
    except Exception as e:
        print(f"[SCRIPT] Initialisation pygame/joystick ignorée ({e})", flush=True)
    return False


def _find_default_config() -> str:
    search_dirs = [
        os.path.join(DEPLOY_DIR, "configs"),
        os.path.join(LEGGED_GYM_ROOT_DIR, "deploy/deploy_mujoco/configs"),
    ]
    for d in search_dirs:
        p = os.path.join(d, "rpl_lane_43dof.yaml")
        if os.path.exists(p):
            return p
    for d in search_dirs:
        matches = sorted(glob.glob(os.path.join(d, "*43dof*.yaml")))
        if matches:
            return matches[0]
    return "g1_terrain.yaml"


def _find_metro_scene() -> str | None:
    scene_dirs = [
        os.path.join(DEPLOY_DIR, "scene"),
        os.path.join(LEGGED_GYM_ROOT_DIR, "deploy/deploy_mujoco/scene"),
    ]
    for d in scene_dirs:
        exact = os.path.join(d, "rico_scene_g1_43dof_canette_mobileFsed.xml")
        if os.path.exists(exact):
            return exact
    for pattern in ("rico_scene*43dof*.xml", "rico_scene*.xml"):
        for d in scene_dirs:
            matches = sorted(glob.glob(os.path.join(d, pattern)))
            if matches:
                return matches[0]
    return None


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

    metro_scene = _find_metro_scene()
    pad_scene = os.environ.get("PAD_SCENE", "").strip()
    if pad_scene:
        if not os.path.isabs(pad_scene):
            pad_scene = os.path.join(DEPLOY_DIR, pad_scene)
        if not os.path.exists(pad_scene):
            raise FileNotFoundError(f"[SCRIPT] PAD_SCENE introuvable : {pad_scene}")
        xml_path = pad_scene
    elif metro_scene is not None:
        xml_path = metro_scene
    else:
        print(
            f"[SCRIPT] ATTENTION : scène métro introuvable dans {DEPLOY_DIR}/scene, repli sur {xml_path}",
            flush=True,
        )

    return config_path, xml_path, config


def _is_end_effector_joint(jname: str) -> bool:
    return ("_hand_" in jname) or ("_gripper_" in jname)


def main() -> None:
    default_cfg = _find_default_config()
    parser = argparse.ArgumentParser(description="Simulateur unifié Unitree G1 / G1-D (Déplacement + Manipulation)")
    parser.add_argument("config_file", type=str, nargs="?", default=default_cfg, help="Fichier YAML de configuration")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "locomotion", "hands", "arms"],
        help="Modules actifs : 'all' (défaut), 'locomotion', 'hands' ou 'arms'",
    )
    parser.add_argument(
        "--no-hands",
        action="store_true",
        help="Désactive les mains/pinces Leap Motion (les garde neutres à 0 rad)",
    )
    parser.add_argument(
        "--no-loco",
        action="store_true",
        help="Désactive le contrôleur de déplacement et fige la base sur place",
    )
    args = parser.parse_args()

    use_loco = (args.only in ("all", "locomotion")) and not args.no_loco
    use_hands = (args.only in ("all", "hands")) and not args.no_hands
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
            print(f"[SCRIPT] ROS 2/Leap indisponible -> mode mains/pinces OFF ({e})", flush=True)
            use_hands = False

    if use_arms and ManipBrasController is None:
        try:
            from controllers.manip_bras import ManipBrasController as _MBC
            ManipBrasController = _MBC
        except ImportError as e:
            if args.only == "arms":
                print(f"[SCRIPT] --only arms nécessite ROS 2 Humble : source /opt/ros/humble/setup.zsh ({e})", flush=True)
                sys.exit(1)
            print(f"[SCRIPT] ROS 2/Bras indisponible -> mode bras OFF ({e})", flush=True)
            use_arms = False

    config_path, xml_path, config = resolve_paths(args.config_file)
    print(f"[SCRIPT] Mode   : {args.only} (loco={use_loco}, arms={use_arms}, hands={use_hands})", flush=True)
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

    # Indexation générique des actionneurs d'effecteurs (Dex3 *_hand_* ou Dex1 *_gripper_*)
    hand_actuators = []
    for j in range(m.njnt):
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if _is_end_effector_joint(jname):
            v_adr = int(m.jnt_dofadr[j])
            m.dof_damping[v_adr] = max(float(m.dof_damping[v_adr]), 0.025)

    for act_id in range(m.nu):
        jnt_id = int(m.actuator_trnid[act_id, 0])
        if jnt_id < 0:
            continue
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jnt_id) or ""
        if _is_end_effector_joint(jname):
            is_pos_servo = (
                m.actuator_biastype[act_id] == mujoco.mjtBias.mjBIAS_AFFINE
                and m.actuator_gainprm[act_id, 0] > 0.0
            )
            hand_actuators.append(
                (act_id, jname, int(m.jnt_qposadr[jnt_id]), int(m.jnt_dofadr[jnt_id]), is_pos_servo)
            )
    print(f"[SCRIPT] {len(hand_actuators)} actionneurs de mains/pinces indexés.", flush=True)

    # Mode unifié permanent : déplacement et manipulation sont toujours actifs ensemble
    always_manip = bool(use_hands or use_arms)
    arbiter = JointArbiter(m, default_angles, body_joint_names, lock_arms_for_manip=always_manip)

    loco = None
    using_virtual_pad = False
    if use_loco:
        using_virtual_pad = _ensure_virtual_gamepad_if_needed()
        try:
            loco = LocomotionController(m, d, config, policy_path, xml_path, DEPLOY_DIR)
        except (Exception, SystemExit) as e:
            if args.only == "locomotion":
                raise
            print(f"[SCRIPT] LocomotionController indisponible ({e}) -> repli base fixe.", flush=True)
            loco = None

    arms = ManipBrasController(m) if use_arms else None
    hands = HandsLeapController(m) if use_hands else None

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
        def __init__(self, pad, keep_manip: bool):
            self._pad = pad
            self.virtual_buttons: set[int] = set()
            self.virtual_axes: dict[int, float] = {}
            self.keep_manip: bool = keep_manip

        def __getattr__(self, name):
            return getattr(self._pad, name)

        def get_numaxes(self):
            return max(int(self._pad.get_numaxes()), 6)

        def get_axis(self, i):
            if i in self.virtual_axes:
                return float(self.virtual_axes[i])
            return float(self._pad.get_axis(i)) if i < self._pad.get_numaxes() else 0.0

        def get_numbuttons(self):
            return max(int(self._pad.get_numbuttons()), 12)

        def get_button(self, i):
            # Maintient le signal manip actif en permanence dans le contrôleur de déplacement
            if i == 1 and self.keep_manip:
                return True
            if i in self.virtual_buttons:
                return True
            return bool(self._pad.get_button(i)) if i < self._pad.get_numbuttons() else False

    pad_proxy = None
    if loco is not None:
        pad_proxy = _PadProxy(loco.pad, always_manip)
        loco.pad = pad_proxy
        loco.manip_lock = always_manip
        if getattr(loco, "rpl_lane", None) is not None:
            loco.rpl_lane.mask_arms_obs = always_manip

    def on_key(keycode: int) -> None:
        if pad_proxy is not None and keycode in KEY_TO_BTN:
            pad_proxy.virtual_buttons.add(KEY_TO_BTN[keycode])
            return
        if pad_proxy is not None and keycode in (ord("I"), ord("i")):
            pad_proxy.virtual_axes[1] = float(np.clip(pad_proxy.virtual_axes.get(1, 0.0) - 0.35, -1.0, 1.0))
            return
        if pad_proxy is not None and keycode in (ord("K"), ord("k")):
            pad_proxy.virtual_axes[1] = float(np.clip(pad_proxy.virtual_axes.get(1, 0.0) + 0.35, -1.0, 1.0))
            return
        if pad_proxy is not None and keycode == 263:  # flèche gauche
            pad_proxy.virtual_axes[3] = float(np.clip(pad_proxy.virtual_axes.get(3, 0.0) - 0.40, -1.0, 1.0))
            return
        if pad_proxy is not None and keycode == 262:  # flèche droite
            pad_proxy.virtual_axes[3] = float(np.clip(pad_proxy.virtual_axes.get(3, 0.0) + 0.40, -1.0, 1.0))
            return
        if pad_proxy is not None and keycode == 32:  # Espace -> stop
            pad_proxy.virtual_axes.clear()
            print("[CLAVIER] Vitesse déplacement remise à zéro.", flush=True)
            return

        if keycode == 265 and loco is not None:  # flèche haut
            loco.nudge_height(+0.02)
        elif keycode == 264 and loco is not None:  # flèche bas
            loco.nudge_height(-0.02)
        elif keycode in (ord("A"), ord("a"), ord("Q"), ord("q"), ord("R"), ord("r")) and arms is not None:
            arms.on_key(keycode)
        elif hands is not None:
            hands.on_key(keycode)

    counter = 0
    try:
        with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
            viewer.cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]) + 0.10]
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 145.0
            viewer.cam.elevation = -18.0

            print("[SCRIPT] Simulation prête (mode unifié déplacement + manipulation actif).", flush=True)
            print("[SCRIPT] Touches : R = reset bras | ↑/↓ ou L/M = hauteur", flush=True)
            if using_virtual_pad:
                print("[SCRIPT] Clavier sans manette : I/K = avancer/reculer | ←/→ = tourner | Espace = stop", flush=True)
            if use_hands:
                print("[SCRIPT] Mains/Pinces Leap : O = ouvert | F = fermé | N = neutre | W = poignets Leap", flush=True)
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

                viewer.cam.lookat[0] += float(d.qpos[0]) - prev_x
                viewer.cam.lookat[1] += float(d.qpos[1]) - prev_y

                counter += 1
                if counter % control_decimation == 0:
                    log_now = (counter % (control_decimation * 50) == 0)

                    if loco is not None:
                        loco.manip_lock = always_manip
                        body_cmd = loco.step(counter)
                        loco.manip_lock = always_manip
                        arbiter.lock_arms_for_manip = always_manip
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
        if loco is not None:
            loco.close()
        if hands is not None:
            hands.close()
        if arms is not None:
            arms.close()


if __name__ == "__main__":
    main()