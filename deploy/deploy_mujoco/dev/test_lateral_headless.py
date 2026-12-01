#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# test_lateral_headless.py — test headless des PAS DE CÔTÉ (commande latérale vy)
# pour chaque modèle actuellement installé, en sim MuJoCo 500 Hz / policy 50 Hz,
# SANS manette. 100 % ADDITIF : aucun fichier de production n'est modifié.
#
# Modèles testés (--model) :
#   rpl_student : policies/rpl_holosoma_model_19999.onnx  (lane RPL Amazon, modèle
#                 actuellement utilisé ; vy JAMAIS entraîné -> on injecte vy dans
#                 command_lin_vel pour mesurer sa réaction hors distribution)
#   rpl_teacher : policies/rpl_original_model_19999.onnx  (teacher RPL, même contrat)
#   stair       : policies/g1_stair_policy.onnx            (lane mjlab_stair, cmd_y libre)
#   motion      : pre_train/g1/motion.pt                  (lane motion.pt de base,
#                 LSTM 12 dof jambes, cmd_scale vy=2.0, max_cmd vy=0.5 en deploy_real)
#
# Séquence (durées surchargeables) : stance 3 s -> vy=+V 5 s -> stance 2 s ->
# vy=-V 5 s -> stance 3 s, avec rampe vy 1.5 m/s^2 (RATE manette production).
#
# Métriques : déplacement latéral monde ΔY par phase, vitesse latérale corps vy_b,
# z min, |roll|/|pitch| max, chute (z<0.30 ou |roll|>0.8 ou |pitch|>0.8).
# Verdict : CHUTE | LATERAL_OK (|ΔY| >= 0.25 m sans chute) | STABLE_SANS_LATERAL.
#
# Lancement (depuis ce dossier) :
#   PYTHONPATH=../.. ~/unitree_env/bin/python test_lateral_headless.py --model rpl_student
#   PYTHONPATH=../.. ~/unitree_env/bin/python test_lateral_headless.py --model all
# ---------------------------------------------------------------------------
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEPLOY = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, _DEPLOY)
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..")))
from legged_gym import LEGGED_GYM_ROOT_DIR  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

import mujoco  # noqa: E402
import yaml  # noqa: E402

from rpl_lane import RPL_KD, RPL_KP, STAND, RplLane, quat_rotate_inverse  # noqa: E402
from test_crouch_and_locomotion_headless import (  # noqa: E402
    _DummyRenderer,
    build_joint_mapping,
    probe_gl,
    quat_to_rpy,
)

ROOT = LEGGED_GYM_ROOT_DIR
POL = os.path.join(ROOT, "deploy", "deploy_mujoco", "policies")
SCENE_43 = os.path.join(ROOT, "deploy", "deploy_mujoco", "scene", "rpl_terrain_43dof.xml")
SCENE_29 = os.path.join(ROOT, "deploy", "deploy_mujoco", "scene", "rpl_terrain_29dof.xml")

RATE_VY = 1.5          # m/s^2, rampe manette production (RATE_CMD[1])
MODELS = {
    "rpl_student": os.path.join(POL, "rpl_holosoma_model_19999.onnx"),
    "rpl_teacher": os.path.join(POL, "rpl_original_model_19999.onnx"),
    "stair": os.path.join(POL, "g1_stair_policy.onnx"),
    "motion": os.path.join(ROOT, "deploy", "pre_train", "g1", "motion.pt"),
    "homie": os.path.join(POL, "homie_deploy_g1_27dof.onnx"),
    "falcon": os.path.join(POL, "falcon_g1_29dof.onnx"),
}

# motion.pt (lane motion / deploy_real g1.yaml) : 12 dof jambes, obs 47
MOTION_LEG_KPS = np.array([100, 100, 100, 150, 40, 40] * 2, dtype=np.float32)
MOTION_LEG_KDS = np.array([2, 2, 2, 4, 2, 2] * 2, dtype=np.float32)
MOTION_ARM_KPS = np.array([300, 300, 300, 100, 100, 50, 50, 20, 20, 20,
                           100, 100, 50, 50, 20, 20, 20], dtype=np.float32)
MOTION_ARM_KDS = np.array([3, 3, 3, 2, 2, 2, 2, 1, 1, 1,
                           2, 2, 2, 2, 1, 1, 1], dtype=np.float32)
MOTION_DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2 + [0.0] * 17, dtype=np.float32)
MOTION_CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)
MOTION_MAX_CMD = np.array([0.8, 0.5, 1.57], dtype=np.float32)  # deploy_real g1.yaml : obs cmd = cmd*cmd_scale*max_cmd
MOTION_ACTION_SCALE = 0.25
MOTION_NUM_OBS = 47   # 3+3+3+12*3+2
MOTION_NUM_ACT = 12

# G1_HOME du contrat stair (PORT_CONTRACT.md:37, sdk2_depth_codec.py:96-104)
G1_HOME = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2 + [0, 0, 0]
                   + [0.35, 0.18, 0, 0.87, 0, 0, 0]
                   + [0.35, -0.18, 0, 0.87, 0, 0, 0], dtype=np.float32)


def get_gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([
        2 * (-qz * qx + qw * qy),
        -2 * (qz * qy + qw * qx),
        1 - 2 * (qw * qw + qz * qz),
    ])


class LateralRplLane(RplLane):
    """RplLane dont step() transmet vy dans command_lin_vel (obs[34:36]).

    Copie conforme de RplLane.step ; seule différence : lin = [[vx*s, vy*s]]
    au lieu de [[vx*s, 0.0]]. stand est forcé par l'appelant (1 en phase vy,
    sinon auto-walk ne s'enclenche pas sur vy seul et lin serait zeroé par s=0).
    """

    def step(self, d, cmd, base_height=None, waist_dofs=None, stand=None):
        vx, vy, wz = float(cmd[0]), float(cmd[1]), float(cmd[2])
        h = self.default_cmd_height if base_height is None else float(base_height)
        h = float(np.clip(h, self.min_cmd_height, self.max_cmd_height))
        w = np.zeros(3, dtype=np.float32) if waist_dofs is None else np.asarray(waist_dofs, dtype=np.float32).reshape(3).copy()
        if stand is None:
            if (abs(vx) > 1e-3 or abs(vy) > 1e-3 or abs(wz) > 1e-3) and self.stand_command == 0.0:
                self.stand_command = 1.0
            s = self.stand_command
        else:
            s = float(stand)
            self.stand_command = s
        lin = np.array([[vx * s, vy * s]], dtype=np.float32)   # <-- vy transmis (test latéral)
        ang = np.array([[wz * s]], dtype=np.float32)

        quat = d.qpos[3:7]
        last_act = self.last_action[0].copy()
        dof_pos_obs = (d.qpos[self.qposadr] - self.default_angles).astype(np.float32)
        frame = np.concatenate([
            last_act,
            (d.qvel[3:6] * 0.25).astype(np.float32),
            ang[0],
            np.array([h * 2.0], dtype=np.float32),
            lin[0],
            np.array([s], dtype=np.float32),
            w,
            dof_pos_obs,
            (d.qvel[self.dofadr] * 0.05).astype(np.float32),
            quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0])),
            self.default_angles[15:29],
        ]).astype(np.float32).reshape(1, -1)
        assert frame.shape[1] == 115, frame.shape

        self.actor_hist.append(frame)
        self.cmd_hist.append(lin)
        self.tick += 1
        if self.tick % 5 == 0:
            self.perc_hist.append(self.render_depth(d).reshape(1, -1))

        actor = self._hist(self.actor_hist, 5, 115)
        perc = self._hist(self.perc_hist, 2, 2592)
        cmdo = self._hist(self.cmd_hist, 1, 2)
        lower = np.concatenate([actor, perc, cmdo], axis=1).astype(np.float32)
        out = self.sess.run([self.out_name], {self.in_lower: lower, self.in_upper: actor})[0]
        action = np.clip(out, -100.0, 100.0).astype(np.float32).reshape(1, 29)
        self.last_action = action.copy()
        return self.default_angles + action[0] * self.action_scale


def make_stair_cfg():
    return {
        "policy_onnx": {
            "inputs": {"obs": [1, 96], "depth": [1, 1, 48, 64],
                       "estimator_h_in": [1, 1, 128], "estimator_c_in": [1, 1, 128],
                       "recurrent_h_in": [1, 1, 256]},
            "outputs": {"actions": [1, 29], "estimator_h_out": [1, 1, 128],
                        "estimator_c_out": [1, 1, 128], "recurrent_h_out": [1, 1, 256]},
        },
        # caméra front_depth ajoutée pour le test (contrat PORT_CONTRACT.md:119 :
        # pos torso (0.10,0,0.10), quat 0.9396926 0 -0.3420201 0 = pitch -50°, fovy 58)
        "policy_camera": {"name": "front_depth", "height": 48, "width": 64, "fovy": 58.0,
                          "depth_clip_min": 0.05, "depth_clip_max": 3.0,
                          "miss_depth_value": 0.05, "normalizer": 3.0,
                          "background_far_fraction": 0.99},
        "default_angles": G1_HOME.copy(),
        "yaw_clip": 0.8,
    }


def build_sequence(vy, dur_stance, dur_vy):
    seq = [("stance1", dur_stance, 0.0), ("vy_plus", dur_vy, +vy),
           ("stance2", dur_stance * 0.66, 0.0), ("vy_minus", dur_vy, -vy),
           ("stance3", dur_stance, 0.0)]
    return seq


def run_model(name, args, log_dir):
    """Lance la séquence latérale pour un modèle. Retourne un dict de métriques."""
    policy_path = MODELS[name]
    seq = build_sequence(args.vy, args.dur_stance, args.dur_vy)
    sim_dt = 0.002
    decim = 10
    control_dt = sim_dt * decim
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"lateral_{name}.csv")

    print("=" * 78)
    print(f"[LAT] modèle={name} policy={policy_path}")
    print(f"[LAT] séquence : " + " | ".join(f"{p[0]}:{p[1]:.0f}s vy={p[2]:+.2f}" for p in seq))

    # --- modèle/scène/lane ---
    lane_rpl = None
    stair = None
    motion_policy = None
    gl = None
    if name in ("rpl_student", "rpl_teacher"):
        m = mujoco.MjModel.from_xml_path(SCENE_43)
        d = mujoco.MjData(m)
        m.opt.timestep = sim_dt
        with open(os.path.join(_DEPLOY, "configs", "rpl_lane_43dof.yaml")) as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        gl = probe_gl(m)
        _orig_renderer = mujoco.Renderer
        if not gl:
            print("[LAT] GL indisponible -> renderer factice (depth constante)")
            mujoco.Renderer = _DummyRenderer
        try:
            lane_rpl = LateralRplLane(policy_path, config, m, d)
        finally:
            mujoco.Renderer = _orig_renderer
        lane_rpl.spawn(d, float(config.get("spawn_z", 0.78)), [0.0, 0.0])
        mujoco.mj_forward(m, d)
        qposadr, dofadr, rpl_act = build_joint_mapping(m, 29)
        kps, kds = np.array(config["kps"], np.float32), np.array(config["kds"], np.float32)
        target_dof_pos = lane_rpl.default_angles.copy()

        def policy_tick(cmd, stand):
            nonlocal target_dof_pos
            target_dof_pos = lane_rpl.step(d, cmd, stand=stand)
            return lane_rpl.last_action[0]
    elif name == "stair":
        from mjlab_stair_policy import MjlabStairPolicy
        scene = args.scene or os.path.join(ROOT, "deploy", "deploy_mujoco", "scene", "flat_frontdepth_scene.xml")
        m = mujoco.MjModel.from_xml_path(scene)
        d = mujoco.MjData(m)
        m.opt.timestep = sim_dt
        m.vis.map.znear = 0.001 / float(m.stat.extent)
        gl = probe_gl(m)
        stair = MjlabStairPolicy(policy_path, make_stair_cfg(), model=m)
        if gl:
            stair_renderer = mujoco.Renderer(m, height=48, width=64)
        else:
            print("[LAT] GL indisponible -> depth factice constante pour la lane stair")
            stair_renderer = None
        d.qpos[0:7] = (0.0, 0.0, args.spawn_z, 1.0, 0.0, 0.0, 0.0)
        d.qpos[7:] = G1_HOME
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        qposadr, dofadr, rpl_act = np.arange(7, 36), np.arange(6, 35), None
        kps, kds = RPL_KP.copy(), RPL_KD.copy()
        action_scale = args.stair_action_scale
        target_dof_pos = G1_HOME.copy()

        def policy_tick(cmd, stand):
            nonlocal target_dof_pos
            cmd_s = stair.target_to_command(cmd)
            if stair_renderer is not None:
                depth_z, _miss = stair.render_depth_z(stair_renderer, d)
            else:
                depth_z = np.full((48, 64), 0.9, dtype=np.float32)
            depth_t = stair.preprocess_depth(depth_z)
            obs96 = stair.build_obs(d, cmd_s)
            action = stair.step(obs96, depth_t)
            target_dof_pos = G1_HOME + action_scale * action
            return action
    elif name in ("homie", "falcon"):
        # lane Homie (OpenHomie deploy.onnx 27dof, obs 456, cmd(3) avec vy) ou Falcon
        # (teacher 29dof, même contrat obs que RPL teacher [1,575] via LateralRplLane)
        if name == "homie":
            from homie_lane import HomieLane
            m = mujoco.MjModel.from_xml_path(SCENE_43)
            d = mujoco.MjData(m)
            m.opt.timestep = sim_dt
            with open(os.path.join(_DEPLOY, "configs", "homie_lane_43dof.yaml")) as f:
                config = yaml.load(f, Loader=yaml.FullLoader)
            lane = HomieLane(policy_path, config, m, d)
            lane.spawn(d)  # spawn auto au contact des semelles
            mujoco.mj_forward(m, d)
            qposadr, dofadr, rpl_act = build_joint_mapping(m, 29)
            kps, kds = np.array(config["kps"], np.float32), np.array(config["kds"], np.float32)
            target_dof_pos = lane.default_angles.copy()

            def policy_tick(cmd, stand):
                nonlocal target_dof_pos
                target_dof_pos = lane.step(d, cmd)
                return lane.last_action
        else:  # falcon : contrat identique RPL teacher (575 obs) -> LateralRplLane avec vy
            m = mujoco.MjModel.from_xml_path(SCENE_43)
            d = mujoco.MjData(m)
            m.opt.timestep = sim_dt
            with open(os.path.join(_DEPLOY, "configs", "rpl_lane_43dof.yaml")) as f:
                config = yaml.load(f, Loader=yaml.FullLoader)
            gl = probe_gl(m)
            _orig = mujoco.Renderer
            if not gl:
                mujoco.Renderer = _DummyRenderer
            try:
                lane = LateralRplLane(policy_path, config, m, d)
            finally:
                mujoco.Renderer = _orig
            lane.spawn(d, float(config.get("spawn_z", 0.78)), [0.0, 0.0])
            mujoco.mj_forward(m, d)
            qposadr, dofadr, rpl_act = build_joint_mapping(m, 29)
            kps, kds = np.array(config["kps"], np.float32), np.array(config["kds"], np.float32)
            target_dof_pos = lane.default_angles.copy()

            def policy_tick(cmd, stand):
                nonlocal target_dof_pos
                target_dof_pos = lane.step(d, cmd, stand=1 if abs(cmd[1]) > 1e-3 else 0)
                return lane.last_action[0]
    elif name == "motion":
        import torch
        m = mujoco.MjModel.from_xml_path(args.scene or SCENE_29)
        d = mujoco.MjData(m)
        m.opt.timestep = sim_dt
        motion_policy = torch.jit.load(policy_path, map_location="cpu")
        d.qpos[0:7] = (0.0, 0.0, args.spawn_z, 1.0, 0.0, 0.0, 0.0)
        ndof = m.nq - 7  # 29 (scènes 29/43 dof) ou 12 (scène officielle g1_12dof.xml)
        if ndof == 12 or args.spawn_zero_joints:
            d.qpos[7:] = 0.0  # spawn officiel deploy_mujoco.py : joints à 0 (jambes tendues, pieds au sol)
        else:
            d.qpos[7:] = MOTION_DEFAULT[:ndof]
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        qposadr, dofadr, rpl_act = np.arange(7, 7 + ndof), np.arange(6, 6 + ndof), None
        if ndof == 12:
            kps, kds = MOTION_LEG_KPS.copy(), MOTION_LEG_KDS.copy()
            default = MOTION_DEFAULT[:12]
        elif args.motion_rpl_kps:
            kps, kds = RPL_KP.copy(), RPL_KD.copy()
            default = MOTION_DEFAULT
        else:
            kps = np.concatenate([MOTION_LEG_KPS, MOTION_ARM_KPS])
            kds = np.concatenate([MOTION_LEG_KDS, MOTION_ARM_KDS])
            default = MOTION_DEFAULT
        action = np.zeros(MOTION_NUM_ACT, dtype=np.float32)
        obs = np.zeros(MOTION_NUM_OBS, dtype=np.float32)
        target_dof_pos = default.copy()

        def policy_tick(cmd, stand):
            nonlocal action, target_dof_pos
            qj = (d.qpos[qposadr] - default)[:12]
            dqj = (d.qvel[dofadr] * 0.05)[:12]
            quat = d.qpos[3:7]
            phase = (counter * sim_dt) % 0.8 / 0.8
            obs[:3] = d.qvel[3:6] * 0.25
            obs[3:6] = get_gravity_orientation(quat)
            obs[6:9] = cmd * MOTION_CMD_SCALE * MOTION_MAX_CMD
            obs[9:21] = qj
            obs[21:33] = dqj
            obs[33:45] = action
            obs[45:47] = [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
            action = motion_policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze()
            if os.environ.get("LAT_DEBUG"):
                print(f"[DBG] counter={counter} obs9={obs[9:33].round(3)} phase={phase:.3f} act={action.round(2)}", flush=True)
            target_dof_pos = default.copy()
            target_dof_pos[:12] = action * MOTION_ACTION_SCALE + default[:12]
            return action
    else:
        raise ValueError(name)

    # --- séquence avec rampe vy ---
    max_ticks = int(sum(p[1] for p in seq) / control_dt) + 10
    tick = 0
    counter = 0
    phase_idx = -1
    phase_t = 0.0
    vy_cur = 0.0
    fallen = False
    y0 = None
    phase_stats = {}
    csv_f = open(log_path, "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["t", "phase", "vy_cmd", "vy_body", "x", "y", "z", "roll", "pitch", "yaw",
                     "act_absmax"])
    t0 = time.time()
    while tick < max_ticks:
        if counter % decim == 0:
            phase_t += control_dt
            if phase_idx < 0 or phase_t >= seq[phase_idx][1]:
                phase_idx += 1
                phase_t = 0.0
                if phase_idx >= len(seq):
                    break
                print(f"[LAT] t={tick*control_dt:6.1f}s -> {seq[phase_idx][0]} (vy={seq[phase_idx][2]:+.2f})", flush=True)
            vy_tgt = seq[phase_idx][2]
            vy_cur += np.clip(vy_tgt - vy_cur, -RATE_VY * control_dt, RATE_VY * control_dt)
            cmd = np.array([0.0, vy_cur, 0.0], dtype=np.float32)
            stand = 1 if abs(vy_cur) > 1e-3 else 0
            act = policy_tick(cmd, stand)
            tick += 1
            if y0 is None:
                y0 = float(d.qpos[1])

        tau = (target_dof_pos - d.qpos[qposadr]) * kps - d.qvel[dofadr] * kds
        if rpl_act is not None:
            d.ctrl[:] = 0.0
            d.ctrl[rpl_act] = tau
        else:
            # 6 moteurs factices freebase en tête (fx..tz) puis les 29 joints
            d.ctrl[:] = np.concatenate([np.zeros(m.nu - tau.shape[0]), tau])
        mujoco.mj_step(m, d)
        counter += 1

        if counter % decim != 0:
            continue
        t = tick * control_dt
        quat = d.qpos[3:7]
        vy_body = float(quat_rotate_inverse(quat, d.qvel[0:3])[1])
        roll, pitch, yaw = quat_to_rpy(quat)
        z = float(d.qpos[2])
        pname = seq[phase_idx][0] if phase_idx < len(seq) else "END"
        writer.writerow([f"{t:.3f}", pname, f"{vy_cur:+.3f}", f"{vy_body:+.3f}",
                         f"{d.qpos[0]:+.3f}", f"{d.qpos[1]:+.3f}", f"{z:.3f}",
                         f"{roll:+.3f}", f"{pitch:+.3f}", f"{yaw:+.3f}", f"{np.abs(act).max():.3f}"])
        st = phase_stats.setdefault(pname, {"n": 0, "vy_b_sum": 0.0, "y_first": None, "y_last": None,
                                            "zmin": 1e9, "roll_max": 0.0, "pitch_max": 0.0})
        st["n"] += 1
        st["vy_b_sum"] += vy_body
        st["y_first"] = float(d.qpos[1]) if st["y_first"] is None else st["y_first"]
        st["y_last"] = float(d.qpos[1])
        st["zmin"] = min(st["zmin"], z)
        st["roll_max"] = max(st["roll_max"], abs(roll))
        st["pitch_max"] = max(st["pitch_max"], abs(pitch))
        if tick % 50 == 0:
            print(f"[LAT] t={t:6.1f}s {pname:<9s} vy_cmd={vy_cur:+.2f} vy_body={vy_body:+.3f} "
                  f"y={d.qpos[1]:+.3f} z={z:.3f} roll={roll:+.3f} pitch={pitch:+.3f}", flush=True)
        if z < 0.30 or abs(roll) > 0.8 or abs(pitch) > 0.8:
            fallen = True
            print(f"[LAT] CHUTE t={t:.1f}s z={z:.3f} roll={roll:+.2f} pitch={pitch:+.2f} phase={pname}", flush=True)
            break
    csv_f.close()

    # --- métriques ---
    res = {"model": name, "policy": policy_path, "fallen": bool(fallen), "phases": {}}
    zmin_g = 1e9
    roll_g = 0.0
    pitch_g = 0.0
    for pname, st in phase_stats.items():
        dy = (st["y_last"] - st["y_first"]) if st["n"] else 0.0
        res["phases"][pname] = {
            "n": st["n"], "dy_m": round(dy, 3),
            "vy_body_mean": round(st["vy_b_sum"] / max(st["n"], 1), 3),
            "zmin": round(st["zmin"], 3), "roll_max": round(st["roll_max"], 3),
            "pitch_max": round(st["pitch_max"], 3),
        }
        zmin_g = min(zmin_g, st["zmin"])
        roll_g = max(roll_g, st["roll_max"])
        pitch_g = max(pitch_g, st["pitch_max"])
    dy_plus = abs(res["phases"].get("vy_plus", {}).get("dy_m", 0.0))
    dy_minus = abs(res["phases"].get("vy_minus", {}).get("dy_m", 0.0))
    res["zmin_global"] = round(zmin_g, 3)
    res["roll_max_global"] = round(roll_g, 3)
    res["pitch_max_global"] = round(pitch_g, 3)
    res["dy_plus_m"] = dy_plus
    res["dy_minus_m"] = dy_minus
    if fallen:
        res["verdict"] = "CHUTE"
    elif max(dy_plus, dy_minus) >= 0.25:
        res["verdict"] = "LATERAL_OK"
    else:
        res["verdict"] = "STABLE_SANS_LATERAL"
    res["wall_s"] = round(time.time() - t0, 1)
    res["log"] = log_path
    print(f"[LAT] {name}: verdict={res['verdict']} dy+={dy_plus:.2f}m dy-={dy_minus:.2f}m "
          f"zmin={res['zmin_global']:.3f} |roll|max={res['roll_max_global']:.3f} "
          f"|pitch|max={res['pitch_max_global']:.3f} fallen={fallen} ({res['wall_s']}s wall)")
    for pname, st in res["phases"].items():
        print(f"    {pname:<9s} dy={st['dy_m']:+.3f} vy_body_moy={st['vy_body_mean']:+.3f} zmin={st['zmin']:.3f}")
    return res


def main():
    p = argparse.ArgumentParser(description="Test headless pas de côté (vy) par modèle")
    p.add_argument("--model", default="all", choices=list(MODELS) + ["all"])
    p.add_argument("--vy", type=float, default=0.30, help="consigne vy latérale (m/s)")
    p.add_argument("--dur-vy", type=float, default=5.0)
    p.add_argument("--dur-stance", type=float, default=3.0)
    p.add_argument("--spawn-z", type=float, default=0.78, help="spawn lane motion (contact semelles)")
    p.add_argument("--scene", default="", help="surcharge scène (lanes stair et motion)")
    p.add_argument("--stair-action-scale", type=float, default=0.25)
    p.add_argument("--motion-rpl-kps", action="store_true", help="lane motion avec kps RPL 29 dof")
    p.add_argument("--spawn-zero-joints", action="store_true",
                   help="spawn joints à 0 (pose XML officielle, deploy_mujoco.py upstream)")
    p.add_argument("--log-dir", default="/tmp/lateral_test")
    args = p.parse_args()
    names = list(MODELS) if args.model == "all" else [args.model]
    results = {}
    for n in names:
        try:
            results[n] = run_model(n, args, args.log_dir)
        except Exception as e:
            results[n] = {"model": n, "verdict": f"ERREUR: {e}", "fallen": True}
            print(f"[LAT] {n} ERREUR: {e}", flush=True)
    summary_path = os.path.join(args.log_dir, "lateral_summary.json")
    os.makedirs(args.log_dir, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print("=" * 78)
    print("RÉSUMÉ LATÉRAL (vy=%.2f m/s) :" % args.vy)
    for n, r in results.items():
        print(f"  {n:<12s} -> {r['verdict']}")
    print(f"summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
