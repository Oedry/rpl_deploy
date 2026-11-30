#!/usr/bin/env python3
"""m4_stab_sim.py — harnais headless M4 : boucle physique réelle de run_sim.py
(PD 500 Hz, policy 50 Hz, LocomotionController + JointArbiter réels, spawn
RplLane) avec le mapping actionneurs VALIDÉ de rpl_actuators.py (M4.0),
sans viewer.

Support M4.1 : PAD_CMD_BRIDGE=1 attache le pont de commande au contrôleur
exactement comme run_sim.py (loco.set_autonomous_source(bridge)).

Usage : python3 m4_stab_sim.py <durée_sim_s> <csv_out>
Env : PAD_CONFIG (défaut configs/rpl_lane.yaml), M4_SCENE, M4_SEED,
      PAD_CMD_BRIDGE=1, M4_CMD_CFG, MUJOCO_GL=egl (rendu depth de la lane).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SCRIPT_DIR = os.path.join(REPO_ROOT, "deploy", "deploy_mujoco")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from controllers.locomotion import LocomotionController  # noqa: E402
from rpl_actuators import build_rpl_actuator_mapping  # noqa: E402
from utils.math_tools import pd_control  # noqa: E402


def resolve_config() -> tuple[str, dict]:
    import yaml
    cfg = os.environ.get("PAD_CONFIG", "configs/rpl_lane.yaml")
    for cand in (cfg, os.path.join(SCRIPT_DIR, cfg), os.path.join(SCRIPT_DIR, "configs", cfg)):
        if os.path.exists(cand):
            with open(cand) as f:
                return cand, yaml.load(f, Loader=yaml.FullLoader)
    raise FileNotFoundError(cfg)


def foot_geom_ids(m) -> tuple[list, list]:
    # P6 : les sphères de contact du pied gauche vivent dans des sous-corps
    # dummy_lf_1..4 (le pied droit a les siennes en geoms directs) — collecter
    # le sous-arbre complet de left/right_ankle_roll_link, sinon le pied
    # gauche n'est jamais mesuré (bug du harnais M5a : ncon_L=0 sur toutes
    # les lignes des CSV char_rep*).
    body_names = {
        b: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")
        for b in range(m.nbody)
    }
    roots = {}
    for side in ("left", "right"):
        roots[side] = next(
            (b for b, n in body_names.items() if n == f"{side}_ankle_roll_link"),
            None,
        )
    out = {}
    for side, root in roots.items():
        members = set()
        if root is not None:
            members.add(root)
            changed = True
            while changed:
                changed = False
                for b in range(m.nbody):
                    if b not in members and m.body_parentid[b] in members:
                        members.add(b)
                        changed = True
        out[side] = [g for g in range(m.ngeom) if m.geom_bodyid[g] in members]
    return out["left"], out["right"]


def contact_forces(m, d, gids) -> tuple[int, float]:
    n, fsum = 0, 0.0
    frc = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 in gids or c.geom2 in gids:
            mujoco.mj_contactForce(m, d, i, frc)
            n += 1
            fsum += float(frc[0])
    return n, fsum


def parse_push(spec: str) -> dict:
    """M4_PUSH="t:dur:fx:fy:fz" (N, temps sim)."""
    t, dur, fx, fy, fz = (float(v) for v in spec.split(":"))
    return {"t": t, "dur": dur, "f": (fx, fy, fz)}


def load_model_with_obstacle(xml_path: str, box_spec: str):
    """M4_OBSTACLE_BOX="x,y,z,hx,hy,hz" (m) : insère une boîte statique et
    charge le modèle (fichier temporaire à côté du XML d'origine, assets OK)."""
    import tempfile
    x, y, z, hx, hy, hz = (float(v) for v in box_spec.split(","))
    xml = open(xml_path).read()
    box = (f'<body name="m5a_obstacle_box" pos="{x} {y} {z}">'
           f'<geom type="box" size="{hx} {hy} {hz}" '
           f'rgba="0.8 0.3 0.2 0.5" friction="1 0.005 0.0001"/></body>')
    xml = xml.replace("</worldbody>", box + "\n</worldbody>", 1)
    tmp = os.path.join(os.path.dirname(xml_path),
                       f"_m5a_obstacle_{os.getpid()}.xml")
    with open(tmp, "w") as f:
        f.write(xml)
    try:
        return mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.unlink(tmp)


def run_sim(duration: float = 30.0, csv_path: str = "", realtime: bool = False,
            live: dict | None = None) -> dict:
    """Boucle M4 complète. Retourne un summary (avec rows si csv_path="").

    `live` : dict optionnel mis à jour à chaque tick de contrôle (accès
    concurrent depuis un thread de test) : live["rows"] (liste partagée),
    live["t"] (temps sim courant)."""
    cfg_path, config = resolve_config()
    policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", REPO_ROOT)
    xml_path = os.environ.get("M4_SCENE", config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", REPO_ROOT))
    simulation_dt = float(config["simulation_dt"])
    decim = int(config["control_decimation"])
    kps = np.array(config["kps"], dtype=np.float32)
    kds = np.array(config["kds"], dtype=np.float32)
    default_angles = np.array(config["default_angles"], dtype=np.float32)
    clip_torque = bool(config.get("clip_torque_to_cmd_range", False))
    assert config.get("format") == "rpl", "harnais M4 : format rpl uniquement"

    m = (load_model_with_obstacle(xml_path, os.environ["M4_OBSTACLE_BOX"])
         if os.environ.get("M4_OBSTACLE_BOX") else
         mujoco.MjModel.from_xml_path(xml_path))
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt

    push = parse_push(os.environ["M4_PUSH"]) if os.environ.get("M4_PUSH") else None
    push_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    from rpl_lane import BODY_JOINT_NAMES, STAND
    if np.allclose(default_angles, 0.0):
        default_angles = STAND.copy()
    mapping = build_rpl_actuator_mapping(m, BODY_JOINT_NAMES)

    # M4.1 : source autonome optionnelle, attachée comme en production.
    # M5a : M4_SCHEDULE=<fichier.json> remplace le pont ROS par une source
    # scriptée (mêmes protocole et chemin contrôleur, temps simulé).
    cmd_bridge = None
    schedule_path = os.environ.get("M4_SCHEDULE", "")
    if schedule_path:
        from m5a_scripted_source import ScriptedSource
        with open(schedule_path) as f:
            import json as _json
            cmd_bridge = ScriptedSource(_json.load(f),
                                        control_dt=simulation_dt * decim)
        print(f"[M5a] source scriptée : {schedule_path}", flush=True)
    elif os.environ.get("PAD_CMD_BRIDGE", "0") == "1":
        from m4_cmd_bridge import M4CmdBridge
        cmd_bridge = M4CmdBridge(config_path=os.environ.get("M4_CMD_CFG", ""))

    arbiter = __import__("arbiter").JointArbiter(m, default_angles, list(BODY_JOINT_NAMES),
                                                 lock_arms_for_manip=False)
    loco = LocomotionController(m, d, config, policy_path, xml_path, SCRIPT_DIR)
    if cmd_bridge is not None:
        loco.set_autonomous_source(cmd_bridge)
        print("[M4] pont de commande attaché au contrôleur", flush=True)

    seed = int(os.environ.get("M4_SEED", "0"))
    if seed:
        d.qpos[0] += 0.01 * seed

    lfoot, rfoot = foot_geom_ids(m)
    nsteps = int(duration / simulation_dt)
    t_fall = None
    rows = []
    t0 = time.time()

    def quat_rpy():
        qw, qx, qy, qz = d.qpos[3:7]
        roll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
        pitch = np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1))
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return roll, pitch, yaw

    for step_i in range(nsteps):
        # M5a : poussée externe (perturbation) sur le bassin
        if push is not None:
            tsim = (step_i + 1) * simulation_dt
            active = push["t"] <= tsim < push["t"] + push["dur"]
            d.xfrc_applied[push_body, :3] = push["f"] if active else 0.0
        tau = pd_control(arbiter.body_target, d.qpos[mapping.qpos_adr], kps,
                         np.zeros_like(kds), d.qvel[mapping.dof_adr], kds)
        if clip_torque:
            tau = np.clip(tau, m.actuator_ctrlrange[mapping.ctrl_idx, 0],
                          m.actuator_ctrlrange[mapping.ctrl_idx, 1])
        d.ctrl[:] = 0.0
        mapping.apply(d, tau)

        mujoco.mj_step(m, d)

        if realtime:
            # cadence temps réel (tests d'intégration : sim time == wall time)
            target = t0 + (step_i + 1) * simulation_dt
            delay = target - time.time()
            if delay > 0:
                time.sleep(delay)

        if (step_i + 1) % decim == 0:
            counter = step_i + 1
            body_cmd = loco.step(counter)
            arbiter.update_locomotion(body_cmd)

            if cmd_bridge is not None and cmd_bridge.quit_requested:
                print("[M4] arrêt demandé par la source autonome", flush=True)
                break

            roll, pitch, yaw = quat_rpy()
            nl, fl = contact_forces(m, d, lfoot)
            nr, fr = contact_forces(m, d, rfoot)
            auto = cmd_bridge.debug_state() if cmd_bridge is not None else {}
            row = [
                round(float(d.time), 4),
                round(float(d.qpos[2]), 4),
                round(float(d.qpos[0]), 4), round(float(d.qpos[1]), 4),
                round(float(roll), 4), round(float(pitch), 4), round(float(yaw), 4),
                *[round(float(v), 4) for v in d.qvel[3:6]],
                round(float(loco.rpl_lane.stand_command), 2),
                *[round(float(v), 4) for v in loco.target_cmd],
                *[round(float(v), 4) for v in loco.cmd],
                round(float(np.linalg.norm(loco.rpl_lane.last_action)), 4),
                round(float(np.linalg.norm(body_cmd - default_angles)), 4),
                nl, round(fl, 2), nr, round(fr, 2),
                int(nl == 0 and nr == 0),
                str(auto.get("mode", "-")),
                str(auto.get("watchdog", "-")),
                round(float(auto.get("last_cmd_age_s", -1.0)), 3),
            ]
            rows.append(row)
            if live is not None:
                live["rows"] = rows
                live["t"] = float(d.time)

            if t_fall is None and d.qpos[2] < 0.40:
                t_fall = float(d.time)
                print(f"[M4] CHUTE t={t_fall:.2f}s z={d.qpos[2]:.2f}", flush=True)

    wall = time.time() - t0
    zmin = min(r[1] for r in rows) if rows else float("nan")
    summary = {
        "config": cfg_path,
        "scene": os.path.basename(xml_path),
        "duration_s": duration,
        "t_fall_s": t_fall if t_fall is not None else "none",
        "z_min": round(float(zmin), 3),
        "x_end": rows[-1][2] if rows else None,
        "y_end": rows[-1][3] if rows else None,
        "wall_s": round(wall, 1),
        "rtf": round(duration / wall, 3) if wall > 0 else None,
    }
    if cmd_bridge is not None:
        summary["cmd_bridge"] = cmd_bridge.debug_state()

    summary["rows"] = rows

    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_sim", "pelvis_z", "x", "y", "roll", "pitch", "yaw", "wx", "wy", "wz",
                        "stand_cmd", "tgt_vx", "tgt_vy", "tgt_wz", "cmd_vx", "cmd_vy", "cmd_wz",
                        "act_l2", "jtgt_dev_l2", "ncon_L", "fz_L", "ncon_R", "fz_R", "airborne",
                        "auto_mode", "watchdog", "cmd_age_s"])
            w.writerows(rows)
        with open(csv_path.replace(".csv", "_summary.json"), "w") as f:
            json.dump({k: v for k, v in summary.items() if k != "rows"}, f, indent=2)
    print("[M4] summary:", json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)

    if cmd_bridge is not None:
        cmd_bridge.close()
    loco.close()
    return summary


def main() -> int:
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    csv_path = sys.argv[2] if len(sys.argv) > 2 else "m4_stab.csv"
    realtime = os.environ.get("M4_REALTIME", "0") == "1"
    summary = run_sim(duration, csv_path, realtime)
    return 0 if summary["t_fall_s"] == "none" else 2


if __name__ == "__main__":
    sys.exit(main())
