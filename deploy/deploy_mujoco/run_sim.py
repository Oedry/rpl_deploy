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

# P6.C : scène canonique attendue pour la fraîcheur du XML généré
CANONICAL_SCENE = os.path.join(DEPLOY_DIR, "scene", "rpl_terrain_29dof.xml")
CANONICAL_ROBOT = os.path.join(DEPLOY_DIR, "scene", "g1_29dof_freebase_local.xml")


def _verify_scene_selection(xml_path: str, config: dict, m) -> None:
    """P6.C : garantit qu'au lancement intégré la scène est bien celle
    attendue (29 DOF) et qu'un XML généré est frais (régénéré après la
    dernière modification des fichiers canoniques).

    - cohérence config/scène via `expected_scene_substring` (clé additive YAML) ;
    - fraîcheur : tout XML sous integration/mujoco/generated/ doit être plus
      récent que la scène canonique ET le robot canonique dont il dérive ;
    - journalisation de l'identité du modèle chargé (njnt, nu, nq).
    """
    expected = config.get("expected_scene_substring")
    if expected and expected not in os.path.basename(xml_path):
        raise SystemExit(
            f"[P6C] REFUS : scène '{xml_path}' incompatible avec la configuration "
            f"(attendu : '{expected}'). Vérifier PAD_SCENE / la configuration."
        )
    if f"{os.sep}integration{os.sep}mujoco{os.sep}generated{os.sep}" in xml_path or \
            "/integration/mujoco/generated/" in xml_path:
        if not os.path.exists(xml_path):
            raise SystemExit(
                f"[P6C] REFUS : scène générée introuvable ({xml_path}) — "
                "relancer make_m3_scene.py."
            )
        for canonical in (CANONICAL_SCENE, CANONICAL_ROBOT):
            if os.path.exists(canonical) and \
                    os.path.getmtime(xml_path) < os.path.getmtime(canonical):
                raise SystemExit(
                    f"[P6C] REFUS : scène générée périmée ({xml_path}) — plus ancienne "
                    f"que la source canonique {canonical}. Relancer make_m3_scene.py."
                )
    print(
        f"[P6C] Modèle chargé : njnt={m.njnt} nu={m.nu} nq={m.nq} "
        f"(scène : {os.path.basename(xml_path)})",
        flush=True,
    )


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
    # P6.C : choix explicite de la configuration — la variante 29 DOF
    # (rpl_lane.yaml) est préférée ; le repli 43 DOF n'est jamais silencieux.
    if os.path.exists(os.path.join(DEPLOY_DIR, "configs/rpl_lane.yaml")):
        default_cfg = "configs/rpl_lane.yaml"
    elif os.path.exists(os.path.join(DEPLOY_DIR, "configs/rpl_lane_43dof.yaml")):
        default_cfg = "configs/rpl_lane_43dof.yaml"
        print("[SCRIPT] AVERTISSEMENT : repli implicite sur la config 43 DOF — "
              "préciser la configuration ou PAD_SCENE explicitement.", flush=True)
    else:
        default_cfg = "g1_terrain.yaml"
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
    manip_lock_override = os.environ.get("PAD_MANIP_LOCK")
    if manip_lock_override not in (None, "0", "1"):
        raise SystemExit("PAD_MANIP_LOCK doit valoir 0 ou 1")

    global HandsLeapController
    if use_hands and HandsLeapController is None:
        from controllers.hands_leap import HandsLeapController as _HLC
        HandsLeapController = _HLC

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
    _verify_scene_selection(xml_path, config, m)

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

    # Verrouillage des bras par défaut dès que le module mains est actif (supprime les gestes parasites RL)
    arbiter = JointArbiter(m, default_angles, body_joint_names, lock_arms_for_manip=use_hands)
    loco = LocomotionController(m, d, config, policy_path, xml_path, DEPLOY_DIR) if use_loco else None
    hands = HandsLeapController(m) if use_hands else None

    # Sans surcharge, conserver le comportement de référence. Le poste
    # opérateur peut garder les bras sous arbitrage Leap tout en autorisant
    # les commandes de locomotion.
    if loco is not None:
        loco.manip_lock = (
            arbiter.lock_arms_for_manip if manip_lock_override is None
            else manip_lock_override == "1"
        )
        if use_hands and not loco.manip_lock:
            print("[MANIP] locomotion active ; bras sous arbitrage Leap.", flush=True)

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
        for idx_in_body, target_val in arbiter.arm_indices:
            d.qpos[qpos_adr[idx_in_body]] = target_val
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        fixed_root_qpos = d.qpos[0:7].copy()
        print(f"[SCRIPT] Mode mains seules : robot posé à xy={spawn_xy}, z={spawn_z}", flush=True)

    def on_key(keycode: int) -> None:
        if keycode in (ord("B"), ord("b")):
            arbiter.lock_arms_for_manip = not arbiter.lock_arms_for_manip
            etat = "VERROUILLÉS (posture manipulation)" if arbiter.lock_arms_for_manip else "LIBÉRÉS (policy RL)"
            print(f"\n[BRAS] Épaules/coudes : {etat}", flush=True)
            if loco is not None:
                loco.manip_lock = arbiter.lock_arms_for_manip
                print(f"[MANIP] Verrou locomotion : {'ON (stance seule + accroupissement)' if loco.manip_lock else 'OFF'}", flush=True)
        elif keycode == 265 and loco is not None:  # flèche haut (GLFW_KEY_UP)
            loco.nudge_height(+0.02)
        elif keycode == 264 and loco is not None:  # flèche bas (GLFW_KEY_DOWN)
            loco.nudge_height(-0.02)
        elif hands is not None:
            hands.on_key(keycode)

    counter = 0
    # --- M3 : pont ROS 2 optionnel (PAD_ROS2_BRIDGE=1), désactivé par défaut.
    # Le pont ne lit que des COPIES de l'état (jamais MjData en concurrent) :
    # la boucle physique reste propriétaire. Aucune dépendance ROS si OFF.
    ros_bridge = None
    if os.environ.get("PAD_ROS2_BRIDGE", "0") == "1":
        try:
            sys.path.insert(0, os.path.join(REPO_ROOT, "integration", "ros2"))
            from m3_bridge import M3RosBridge

            ros_bridge = M3RosBridge(m, d, xml_path)
            # M5b : état locomotion publié sur /g1_pipeline/loco_state.
            # Callable lu par le thread ROS du pont (copies de scalaires,
            # jamais MjData ; aucun coût dans la boucle 500 Hz).
            if loco is not None:
                def _loco_state(cb=cmd_bridge, lc=loco):
                    auto = cb.debug_state() if cb is not None else {}
                    # P6.A : body_state = scalaires copiés à 50 Hz par
                    # _snapshot_body_state (contacts des deux pieds, attitude,
                    # hauteur, gyro, gardien) — jamais MjData lu ici.
                    state = {
                        "stand_command": float(lc.rpl_lane.stand_command),
                        "stand_forced": bool(lc._stand_forced),
                        "cmd": [float(v) for v in lc.cmd],
                        "auto_mode": auto.get("mode", "manual"),
                        "watchdog": auto.get("watchdog", "-"),
                    }
                    body = getattr(lc, "body_state", None)
                    if isinstance(body, dict):
                        state.update(body)
                    return state
                ros_bridge.set_loco_provider(_loco_state)
            print("[SCRIPT] Pont ROS 2 M3 activé (PAD_ROS2_BRIDGE=1).", flush=True)
        except Exception as exc:
            ros_bridge = None
            print(f"[SCRIPT] Pont ROS 2 M3 NON activé : {exc!r}", flush=True)
    try:
        with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
            viewer.cam.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]) + 0.10]
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 145.0
            viewer.cam.elevation = -18.0

            print("[SCRIPT] Simulation prête. Fermer la fenêtre ou appuyer sur Start pour arrêter.", flush=True)
            print("[SCRIPT] Touches : B = verrou bras (mode manip : stance seule, ↑/↓ = accroupissement), W = poignets Leap, O/F/N = calibration", flush=True)
            while viewer.is_running():
                step_start = time.time()

                if fixed_root_qpos is not None:
                    d.qpos[0:7] = fixed_root_qpos
                    d.qvel[0:6] = 0.0

                tau = pd_control(arbiter.body_target, d.qpos[qpos_adr], kps, np.zeros_like(kds), d.qvel[dof_adr], kds)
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

                if ros_bridge is not None:
                    ros_bridge.tick(m, d)

                viewer.cam.lookat[0] += float(d.qpos[0]) - prev_x
                viewer.cam.lookat[1] += float(d.qpos[1]) - prev_y

                counter += 1
                if counter % control_decimation == 0:
                    if loco is not None:
                        body_cmd = loco.step(counter)
                        arbiter.update_locomotion(body_cmd)
                        if loco.quit_requested:
                            break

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


if __name__ == "__main__":
    main()