#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# test_crouch_and_locomotion_headless.py — vérification autonome SANS manette
# du pipeline lane RPL (amazon-far/RPL) sur G1 43 dof (2 mains 3 doigts).
#
# 100 % ADDITIF : aucun fichier de production n'est modifié. Le script réutilise
# rpl_lane.RplLane (contrat ONNX inchangé) via une sous-classe qui expose les
# entrées de commande aujourd'hui FIGÉES dans le déploiement manette :
#   - command_base_height  (root height, échelle 2.0 — rpl_lane.py:159, fixe 0.75*2.0)
#   - command_waist_dofs   (3 dofs taille yaw/roll/pitch — rpl_lane.py:162, fixe 0)
#   - command_stand        (flag stance=0 / walk=1 — rpl_lane.py:147, auto one-way)
#
# Modes :
#   --dry-run   : pas de physique, pas de manette. Vérifie les shapes ONNX
#                 ([1,5761]+[1,575] -> [1,29]), NaN/Inf, plages d'actions, et
#                 la SENSIBILITÉ de la policy aux entrées root height / waist /
#                 stand (delta d'actions vs cas nominal).
#   --sim       : boucle MuJoCo headless complète (500 Hz x décimation 10 = 50 Hz,
#                 PD RPL_KP/RPL_KD, remapping par nom des 29 joints du contrat,
#                 moteurs des mains laissés à ctrl=0 comme en production) avec
#                 la séquence temporelle :
#                   P1 stance neutre | P2 walk fwd/back/yaw L/R | P3 crouch
#                   progressif en stance strict (paliers de root height + léger
#                   pitch de taille) | P4 verrouillage crouch != walk.
#
# Lancement (depuis ce dossier) :
#   PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
#     ~/unitree_env/bin/python test_crouch_and_locomotion_headless.py --dry-run
#   PYTHONPATH=../.. OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 \
#     ~/unitree_env/bin/python test_crouch_and_locomotion_headless.py --sim
# Options : --config configs/rpl_lane_43dof.yaml (défaut) | --scene <xml> |
#   --crouch-min 0.50 | --log /tmp/test_crouch_headless_log.csv | --max-sim-s 60
# ---------------------------------------------------------------------------
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEPLOY = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))  # deploy/deploy_mujoco (rpl_lane, ...)
sys.path.insert(0, _DEPLOY)
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..")))  # racine repo (legged_gym)
from legged_gym import LEGGED_GYM_ROOT_DIR  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

import mujoco  # noqa: E402
import yaml  # noqa: E402

from rpl_lane import (  # noqa: E402
    BODY_JOINT_NAMES,
    RplLane,
    quat_rotate_inverse,
)

# Constantes du contrat RPL reprises de rpl_lane.py (command_* dans l'obs 115 termes)
BASE_HEIGHT_SCALE = 2.0   # command_base_height = h_m * 2.0  (rpl_lane.py:159)
NOMINAL_HEIGHT = 0.75     # seule valeur de hauteur dans le déploiement actuel (codée en dur)
# Layout de la frame obs 115 termes (ordre rpl_lane.py::step) — pour vérification dry-run
OBS_IDX = {
    "last_action": (0, 29), "base_ang_vel": (29, 32), "cmd_ang_vel": (32, 33),
    "cmd_base_height": (33, 34), "cmd_lin_vel": (34, 36), "cmd_stand": (36, 37),
    "cmd_waist_dofs": (37, 40), "dof_pos": (40, 69), "dof_vel": (69, 98),
    "projected_gravity": (98, 101), "ref_upper_dof_pos": (101, 115),
}

# Rampe de la manette en production (deploy_mujoco_pad.py RATE) + rampes douces
# pour les nouvelles commandes hauteur/taille (pas de saut de consigne).
RATE_CMD = np.array([3.0, 1.5, 4.0], dtype=np.float64)     # vx, vy, wz (m/s, rad/s par s)
RATE_HEIGHT = 0.08                                          # m/s
RATE_WAIST = 0.25                                           # rad/s

# Verrouillage crouch != walk : tant que la hauteur cible est sous NOMINAL - HYST,
# aucune commande de marche n'est transmise (on force vx=vy=wz=0 et stand=0).
LOCK_HYST = 0.05

SAT_ACT_THRESH = 5.0   # |action| > 5 = saturation "molle" (clip dur à ±100, échelle 0.25)


class _DummyRenderer:
    """Renderer factice (pas de GL headless) : profondeur constante 1.05 m
    -> normalisée 0.0 (sol plat à ~1 m), suffisant pour le dry-run et le sim
    sur sol plat si aucun contexte GL n'est disponible."""

    def __init__(self, *a, **k):
        pass

    def enable_depth_rendering(self):
        pass

    def disable_depth_rendering(self):
        pass

    def update_scene(self, *a, **k):
        pass

    def render(self):
        return np.full((135, 240), 1.05, dtype=np.float32)


def probe_gl(m):
    for gl in ("egl", "osmesa", "glfw"):
        os.environ["MUJOCO_GL"] = gl
        try:
            r = mujoco.Renderer(m, height=8, width=8)
            del r
            return gl
        except Exception:
            continue
    return None


class HeadlessRplLane(RplLane):
    """RplLane + commandes explicites base_height / waist_dofs / stand.

    step() = copie conforme de RplLane.step avec 3 paramètres ajoutés ; sans eux,
    le comportement est strictement identique à la production (auto-walk one-way,
    command_base_height = 0.75*2.0, command_waist_dofs = 0)."""

    def __init__(self, policy_path, config, m, d, gl_ok=True):
        self._gl_ok = gl_ok
        if not gl_ok:
            self._orig_renderer = mujoco.Renderer
            mujoco.Renderer = _DummyRenderer
        try:
            super().__init__(policy_path, config, m, d)
        finally:
            if not gl_ok:
                mujoco.Renderer = self._orig_renderer

    def step(self, d, cmd, base_height=NOMINAL_HEIGHT, waist_dofs=None, stand=None):
        """Délègue à RplLane.step (paramètres identiques depuis l'extension) et
        retourne (target_dof_pos[29], action[1,29]) pour les logs du test."""
        target = super().step(d, cmd, base_height=base_height, waist_dofs=waist_dofs, stand=stand)
        return target, self.last_action


# ---------------------------------------------------------------------------
# Séquence temporelle de test (consignes CIBLES ; la rampe lisse ensuite)
# ---------------------------------------------------------------------------
def build_sequence(crouch_min):
    """Retourne une liste de (phase, durée_s, cible) où cible = dict avec
    vx, vy, wz, h (root height m), waist (3,) [yaw, roll, pitch], stand (0/1)."""
    seq = []

    def add(name, dur, **kw):
        c = dict(vx=0.0, vy=0.0, wz=0.0, h=NOMINAL_HEIGHT, waist=(0.0, 0.0, 0.0), stand=0)
        c.update(kw)
        seq.append((name, dur, c))

    # Phase 1 — init & stance neutre
    add("P1_stance_init", 4.0)
    # Phase 2 — locomotion de base (mode walk explicite, comme l'auto-walk)
    add("P2a_walk_fwd", 5.0, vx=0.30, stand=1)
    add("P2b_stance", 2.5)
    add("P2c_walk_back", 4.0, vx=-0.30, stand=1)
    add("P2d_stance", 2.5)
    add("P2e_yaw_left", 3.0, wz=+0.50, stand=1)
    add("P2f_yaw_right", 3.0, wz=-0.50, stand=1)
    add("P2g_stance", 2.5)
    # Phase 3 — accroupissement progressif en stance STRICT (vitesses nulles)
    # paliers de root height, léger pitch de taille (waist_pitch) pour compenser
    hs = list(np.arange(NOMINAL_HEIGHT - 0.05, crouch_min - 1e-9, -0.05)) + [crouch_min]
    for i, h in enumerate(hs):
        add(f"P3_crouch_step{i + 1}_h={h:.2f}", 2.0, h=float(h), waist=(0.0, 0.0, 0.10), stand=0)
    add(f"P3_hold_crouch_h={crouch_min:.2f}", 3.0, h=crouch_min, waist=(0.0, 0.0, 0.10), stand=0)
    # Phase SCAN (au fond du crouch, pieds immobiles, stance strict) : balayage yaw
    # de la taille via command_waist_dofs[0] -> rotation du torse_link et donc des
    # 3 caméras (tête non motorisée : caméras fixées sur torso_link, aucun DOF cou).
    # Rampe lente RATE_WAIST=0.25 rad/s : +0.5 -> -0.5 -> 0 rad.
    add("P3_SCAN_yaw_left", 2.5, h=crouch_min, waist=(+0.50, 0.0, 0.10), stand=0)
    add("P3_SCAN_yaw_right", 4.5, h=crouch_min, waist=(-0.50, 0.0, 0.10), stand=0)
    add("P3_SCAN_center", 2.5, h=crouch_min, waist=(0.0, 0.0, 0.10), stand=0)
    for i, h in enumerate(reversed(hs[:-1])):
        add(f"P3_standup_step{i + 1}_h={h:.2f}", 2.0, h=float(h), waist=(0.0, 0.0, 0.05), stand=0)
    add("P3_stance_nominal", 2.0)
    # Phase 4 — verrouillage crouch != walk : on TENTE d'envoyer vx en crouch
    # (le générateur bloque), puis on re-teste la marche une fois debout.
    add("P4_lock_try_walk_in_crouch", 4.0, vx=0.30, h=crouch_min, waist=(0.0, 0.0, 0.10),
        stand=0)   # vx sera REFUSÉ par le verrou -> envoyé à 0
    add("P4_walk_after_standup", 3.0, vx=0.20, stand=1)
    add("P4_end_stance", 2.0)
    return seq


class CommandSequencer:
    """Génère la consigne envoyée à la policy à l'instant t, avec rampes
    (slew) identiques à la production pour vx/vy/wz + rampes douces pour
    hauteur et taille. Implémente le verrouillage crouch != walk."""

    def __init__(self, seq, control_dt):
        self.seq = seq
        self.control_dt = control_dt
        self.t = 0.0
        self.phase_idx = -1
        self.phase_t = 0.0
        self.cur = dict(vx=0.0, vy=0.0, wz=0.0, h=NOMINAL_HEIGHT, waist=np.zeros(3), stand=0.0)
        self.refused = False
        self._lock_was_refused = False

    def _target(self):
        if self.phase_idx < 0 or self.phase_idx >= len(self.seq):
            return None
        return self.seq[self.phase_idx][2]

    def update(self):
        self.t += self.control_dt
        self.phase_t += self.control_dt
        if self.phase_idx < 0 or self.phase_t >= self.seq[self.phase_idx][1]:
            self.phase_idx += 1
            self.phase_t = 0.0
            if self.phase_idx < len(self.seq):
                print(f"[SEQ] t={self.t:6.1f}s -> phase {self.seq[self.phase_idx][0]}", flush=True)
        tgt = self._target()
        if tgt is None:
            return None
        # verrouillage crouch != walk, sur la hauteur EFFECTIVE courante (après rampe) :
        # tant que h < nominal - hyst, aucune commande de marche n'est transmise
        self.refused = False
        if self.cur["h"] < NOMINAL_HEIGHT - LOCK_HYST and (
                abs(tgt["vx"]) > 1e-3 or abs(tgt["vy"]) > 1e-3 or abs(tgt["wz"]) > 1e-3):
            if not self._lock_was_refused:
                print(f"[LOCK] t={self.t:6.1f}s phase={self.seq[self.phase_idx][0]} : commande marche "
                      f"vx={tgt['vx']:+.2f} vy={tgt['vy']:+.2f} wz={tgt['wz']:+.2f} REFUSÉE "
                      f"(h_courant={self.cur['h']:.2f} < {NOMINAL_HEIGHT - LOCK_HYST:.2f}) -> vx=vy=wz=0, stand=0 "
                      f"jusqu'au retour à h>={NOMINAL_HEIGHT - LOCK_HYST:.2f}", flush=True)
            tgt = dict(tgt, vx=0.0, vy=0.0, wz=0.0, stand=0)
            self.refused = True
        self._lock_was_refused = self.refused
        dt = self.control_dt
        self.cur["vx"] += np.clip(tgt["vx"] - self.cur["vx"], -RATE_CMD[0] * dt, RATE_CMD[0] * dt)
        self.cur["vy"] += np.clip(tgt["vy"] - self.cur["vy"], -RATE_CMD[1] * dt, RATE_CMD[1] * dt)
        self.cur["wz"] += np.clip(tgt["wz"] - self.cur["wz"], -RATE_CMD[2] * dt, RATE_CMD[2] * dt)
        self.cur["h"] += np.clip(tgt["h"] - self.cur["h"], -RATE_HEIGHT * dt, RATE_HEIGHT * dt)
        tw = np.asarray(tgt["waist"], dtype=np.float64)
        self.cur["waist"] = self.cur["waist"] + np.clip(tw - self.cur["waist"], -RATE_WAIST * dt, RATE_WAIST * dt)
        self.cur["stand"] = float(tgt["stand"])
        return self.cur

    @property
    def phase_name(self):
        if 0 <= self.phase_idx < len(self.seq):
            return self.seq[self.phase_idx][0]
        return "END"


# ---------------------------------------------------------------------------
# Utilitaires sim
# ---------------------------------------------------------------------------
def quat_to_rpy(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def body_name(m, geom_id):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[geom_id])) or ""


def classify_contacts(m, d):
    """Retourne (n_contacts_pieds, n_auto_collisions_mains).
    Pied = geom dont le body contient 'ankle_roll_link'. Main = body contenant
    'hand'. Auto-collision main = contact main vs non-main (hors floor)."""
    n_foot = 0
    n_hand_self = 0
    for i in range(d.ncon):
        g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
        b1, b2 = body_name(m, g1), body_name(m, g2)
        foot = ("ankle_roll_link" in b1) or ("ankle_roll_link" in b2)
        hand1 = "hand" in b1
        hand2 = "hand" in b2
        if foot:
            n_foot += 1
        if (hand1 and not hand2) or (hand2 and not hand1):
            other = b2 if hand1 else b1
            if "floor" not in body_name(m, g2 if hand1 else g1):
                n_hand_self += 1
    return n_foot, n_hand_self


def load_config_and_paths(args):
    config_file = args.config
    candidates = [
        config_file,
        os.path.join(_DEPLOY, config_file),
        os.path.join(_DEPLOY, "configs", config_file),
        os.path.join(_DEPLOY, "configs", os.path.basename(config_file)),
        os.path.join(LEGGED_GYM_ROOT_DIR, "deploy", "deploy_mujoco", "configs", os.path.basename(config_file)),
    ]
    config_path = next((c for c in candidates if os.path.exists(c)), candidates[-1])
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    if args.scene:
        xml_path = args.scene
        if not os.path.isabs(xml_path):
            xml_path = os.path.join(_DEPLOY, xml_path)
    return config_path, config, policy_path, xml_path


def build_joint_mapping(m, ndof):
    """Identique à deploy_mujoco_pad.py : slices [7:7+N] si modèle 29 dof,
    sinon remapping PAR NOM des BODY_JOINT_NAMES + actuateurs (RPL_ACT)."""
    if m.njnt == 1 + ndof:
        qposadr = np.arange(7, 7 + ndof, dtype=int)
        dofadr = np.arange(6, 6 + ndof, dtype=int)
        rpl_act = None
    else:
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in BODY_JOINT_NAMES]
        if any(j < 0 for j in jids):
            raise ValueError("joints du contrat absents du modèle")
        qposadr = np.array([m.jnt_qposadr[j] for j in jids], dtype=int)
        dofadr = np.array([m.jnt_dofadr[j] for j in jids], dtype=int)
        rpl_act = np.full(ndof, -1, dtype=int)
        for i, j in enumerate(jids):
            for a in range(m.nu):
                if int(m.actuator_trnid[a, 0]) == j:
                    rpl_act[i] = a
                    break
    return qposadr, dofadr, rpl_act


# ---------------------------------------------------------------------------
# Mode dry-run : tenseurs uniquement
# ---------------------------------------------------------------------------
def run_dry_run(args, config, policy_path, xml_path):
    print("=" * 78)
    print("DRY-RUN — vérification de tenseurs (pas de physique, pas de manette)")
    print("=" * 78)
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = config["simulation_dt"]
    gl = probe_gl(m)
    print(f"[DRY] GL headless : {gl or 'INDISPONIBLE -> renderer factice (depth constante 1.05 m)'}")
    lane = HeadlessRplLane(policy_path, config, m, d, gl_ok=gl is not None)
    lane.spawn(d, float(config.get("spawn_z", 0.78)), list(config.get("spawn_xy", [0.0, 0.0])))
    mujoco.mj_forward(m, d)

    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        status = "OK " if cond else "FAIL"
        if not cond:
            ok = False
        print(f"[DRY] [{status}] {name} {detail}")

    # --- 1 tick nominal, vérification shapes / NaN / champs de commande ---
    tgt, action = lane.step(d, (0.0, 0.0, 0.0))
    actor = lane._hist(lane.actor_hist, 5, 115)
    perc = lane._hist(lane.perc_hist, 2, 2592)
    cmdo = lane._hist(lane.cmd_hist, 1, 2)
    lower = np.concatenate([actor, perc, cmdo], axis=1)
    check("shape lower", lower.shape == (1, 5761), str(lower.shape))
    check("shape upper", actor.shape == (1, 575), str(actor.shape))
    check("shape action", action.shape == (1, 29), str(action.shape))
    check("pas de NaN/Inf obs lower", bool(np.isfinite(lower).all()))
    check("pas de NaN/Inf obs upper", bool(np.isfinite(actor).all()))
    check("pas de NaN/Inf action", bool(np.isfinite(action).all()))
    f = lane.actor_hist[-1][0]
    a, b = OBS_IDX["cmd_base_height"]
    check("cmd_base_height nominal = 0.75*2.0", abs(f[a:b][0] - 1.5) < 1e-6, f"={f[a:b][0]:.3f}")
    a, b = OBS_IDX["cmd_waist_dofs"]
    check("cmd_waist_dofs = 0 (prod)", bool(np.allclose(f[a:b], 0.0)), f"={f[a:b]}")
    a, b = OBS_IDX["cmd_stand"]
    check("cmd_stand = 0 (stance)", f[a:b][0] == 0.0, f"={f[a:b][0]:.1f}")
    a, b = OBS_IDX["cmd_lin_vel"]
    check("cmd_lin_vel = 0 en stance vx=0", bool(np.allclose(f[a:b], 0.0)))
    print(f"[DRY] action nominale : min={action.min():+.3f} max={action.max():+.3f} "
          f"|max|={np.abs(action).max():.3f} mean={action.mean():+.4f}")

    # --- gating stand : vx=0.5 avec stand forcé 0 -> lin vel zeroée dans l'obs ---
    lane2 = HeadlessRplLane(policy_path, config, m, d, gl_ok=gl is not None)
    lane2.spawn(d, float(config.get("spawn_z", 0.78)))
    mujoco.mj_forward(m, d)
    lane2.step(d, (0.5, 0.0, 0.0), stand=0)
    f = lane2.actor_hist[-1][0]
    a, b = OBS_IDX["cmd_lin_vel"]
    check("stand=0 -> cmd_lin_vel zero malgré vx=0.5", bool(np.allclose(f[a:b], 0.0)), f"={f[a:b]}")
    a, b = OBS_IDX["cmd_stand"]
    check("stand=0 -> cmd_stand=0", f[a:b][0] == 0.0)
    lane2.step(d, (0.5, 0.0, 0.0), stand=1)
    f = lane2.actor_hist[-1][0]
    a, b = OBS_IDX["cmd_lin_vel"]
    check("stand=1 -> cmd_lin_vel=[0.5,0]", abs(f[a] - 0.5) < 1e-6 and abs(f[a + 1]) < 1e-6, f"={f[a:b]}")

    # --- sensibilité de la policy aux entrées aujourd'hui figées ---
    print("[DRY] --- sensibilité de la policy aux entrées root height / waist / stand ---")

    def run_case(h, waist, stand, cmd=(0.0, 0.0, 0.0), n=25):
        ln = HeadlessRplLane(policy_path, config, m, d, gl_ok=gl is not None)
        ln.spawn(d, float(config.get("spawn_z", 0.78)))
        mujoco.mj_forward(m, d)
        acts = []
        for _ in range(n):
            _, act = ln.step(d, cmd, base_height=h, waist_dofs=waist, stand=stand)
            acts.append(act[0].copy())
        return np.mean(np.stack(acts[-10:], axis=0), axis=0)  # [29]

    base = run_case(NOMINAL_HEIGHT, (0, 0, 0), 0)
    print(f"[DRY] référence (h=0.75, waist=0, stance) : |a|max={np.abs(base).max():.3f}")
    for h in (0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40):
        a_h = run_case(h, (0, 0, 0), 0)
        dmax = float(np.abs(a_h - base).max())
        check(f"sensibilité root height h={h:.2f}", dmax > 1e-3, f"max|Δaction|={dmax:.4f}")
    for w in ((0, 0, 0.10), (0, 0, 0.20), (0.10, 0, 0), (0, 0.10, 0)):
        a_w = run_case(NOMINAL_HEIGHT, w, 0)
        dmax = float(np.abs(a_w - base).max())
        check(f"sensibilité waist_dofs={w}", dmax > 1e-3, f"max|Δaction|={dmax:.4f}")
    a_walk = run_case(NOMINAL_HEIGHT, (0, 0, 0), 1, cmd=(0.3, 0.0, 0.0))
    dmax = float(np.abs(a_walk - base).max())
    check("sensibilité stand=1 + vx=0.3 (walk)", dmax > 1e-3, f"max|Δaction|={dmax:.4f}")

    # --- stabilité sur 200 ticks (historique rempli) : pas de NaN, pas de dérive ---
    lane3 = HeadlessRplLane(policy_path, config, m, d, gl_ok=gl is not None)
    lane3.spawn(d, float(config.get("spawn_z", 0.78)))
    mujoco.mj_forward(m, d)
    worst = 0.0
    nan_seen = False
    for i in range(200):
        _, act = lane3.step(d, (0.0, 0.0, 0.0), base_height=NOMINAL_HEIGHT)
        nan_seen |= not bool(np.isfinite(act).all())
        worst = max(worst, float(np.abs(act).max()))
    check("200 ticks stance : pas de NaN", not nan_seen)
    check("200 ticks stance : |action| reste borné", worst < 100.0, f"|max| max={worst:.3f}")

    print(f"[DRY] RÉSULTAT : {'TOUS LES CHECKS PASSENT' if ok else 'DES CHECKS ONT ÉCHOUÉ'}")
    return ok


# ---------------------------------------------------------------------------
# Mode sim : boucle MuJoCo headless complète avec la séquence 4 phases
# ---------------------------------------------------------------------------
def run_sim(args, config, policy_path, xml_path):
    print("=" * 78)
    print("SIM — boucle MuJoCo headless 50 Hz, G1 43 dof (mains 3 doigts, ctrl=0)")
    print("=" * 78)
    simulation_dt = float(config["simulation_dt"])
    decimation = int(config["control_decimation"])
    control_dt = simulation_dt * decimation
    kps = np.array(config["kps"], dtype=np.float32)
    kds = np.array(config["kds"], dtype=np.float32)
    ndof = int(config["num_actions"])
    max_cmd = np.array(config.get("max_cmd", [1.0, 0.0, 1.0]), dtype=np.float32)

    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt
    qposadr, dofadr, rpl_act = build_joint_mapping(m, ndof)
    print(f"[SIM] modèle : nq={m.nq} nv={m.nv} nu={m.nu} njnt={m.njnt} | "
          f"contrat {ndof} joints (remapping {'par nom' if rpl_act is not None else 'slices'}) | "
          f"max_cmd={max_cmd.tolist()}")

    gl = probe_gl(m)
    if gl:
        print(f"[SIM] GL headless : {gl} (vraies caméras depth)")
    else:
        print("[SIM] GL indisponible -> renderer factice (depth constante) : le sim reste "
              "valable sur sol plat pour la locomotion/crouch, la perception est neutre")
    lane = HeadlessRplLane(policy_path, config, m, d, gl_ok=gl is not None)
    spawn_xy = [float(v) for v in os.environ.get("HEADLESS_SPAWN_XY", "").split(",")] \
        if os.environ.get("HEADLESS_SPAWN_XY") else list(config.get("spawn_xy", [0.0, 0.0]))
    lane.spawn(d, float(config.get("spawn_z", 0.78)), spawn_xy)
    mujoco.mj_forward(m, d)

    seq = build_sequence(args.crouch_min)
    sequencer = CommandSequencer(seq, control_dt)

    log_path = args.log
    csv_f = open(log_path, "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow([
        "t", "phase", "stand", "vx", "vy", "wz", "h_cmd", "waist_yaw", "waist_roll",
        "waist_pitch", "lock_refused", "act_min", "act_max", "act_absmax", "act_sat_n",
        "act_nan", "x", "y", "z_pelvis", "roll", "pitch", "yaw", "foot_contacts", "hand_selfcol",
        "waist_yaw_q", "waist_roll_q", "waist_pitch_q",
    ])

    waist_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
                  for n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
    waist_qadr = [m.jnt_qposadr[j] for j in waist_jids]

    max_ticks = int(args.max_sim_s / control_dt)
    tick = 0          # ticks policy (50 Hz)
    counter = 0       # pas de physique (500 Hz)
    fallen = False
    min_z_seen = 1e9
    max_abs_act_seen = 0.0
    max_sat_seen = 0
    crouch_min_z = None
    phase_stats = {}
    target_dof_pos = lane.default_angles.copy()
    action = lane.last_action
    cur = None

    print(f"[SIM] séquence : {len(seq)} phases, {sum(s[1] for s in seq):.1f} s sim max "
          f"({args.max_sim_s} s cap), crouch_min={args.crouch_min} m, log={log_path}")
    t0 = time.time()
    while tick < max_ticks:
        if counter % decimation == 0:
            cur = sequencer.update()
            if cur is None:
                break
            cmd = np.array([cur["vx"], cur["vy"], cur["wz"]], dtype=np.float32)
            cmd[0] = np.clip(cmd[0], -max_cmd[0], max_cmd[0])
            cmd[1] = np.clip(cmd[1], -max_cmd[1], max_cmd[1])  # max_cmd[1]=0 en lane rpl -> vy=0
            cmd[2] = np.clip(cmd[2], -max_cmd[2], max_cmd[2])
            target_dof_pos, action = lane.step(
                d, cmd, base_height=cur["h"], waist_dofs=cur["waist"], stand=cur["stand"])
            tick += 1

        # PD recalculé à CHAQUE pas de physique (500 Hz) avec la cible maintenue,
        # strictement identique au harness deploy_mujoco_pad.py ; ctrl par nom si 43 dof
        tau = (target_dof_pos - d.qpos[qposadr]) * kps - d.qvel[dofadr] * kds
        if rpl_act is not None:
            d.ctrl[:] = 0.0
            d.ctrl[rpl_act] = tau
        else:
            d.ctrl[:] = np.concatenate([np.zeros(m.nu - ndof), tau])
        mujoco.mj_step(m, d)
        counter += 1

        if counter % decimation != 0:
            continue
        t = tick * control_dt
        a = action[0]
        act_nan = not bool(np.isfinite(a).all())
        act_absmax = float(np.abs(a).max())
        act_sat = int(np.sum(np.abs(a) > SAT_ACT_THRESH))
        max_abs_act_seen = max(max_abs_act_seen, act_absmax)
        max_sat_seen = max(max_sat_seen, act_sat)
        z = float(d.qpos[2])
        min_z_seen = min(min_z_seen, z)
        if sequencer.phase_name.startswith("P3"):
            crouch_min_z = z if crouch_min_z is None else min(crouch_min_z, z)
        roll, pitch, yaw = quat_to_rpy(d.qpos[3:7])
        n_foot, n_hand = classify_contacts(m, d)
        wq = [float(d.qpos[q]) for q in waist_qadr]
        writer.writerow([
            f"{t:.3f}", sequencer.phase_name, f"{cur['stand']:.0f}", f"{cmd[0]:+.3f}", f"{cmd[1]:+.3f}",
            f"{cmd[2]:+.3f}", f"{cur['h']:.3f}", f"{cur['waist'][0]:+.3f}", f"{cur['waist'][1]:+.3f}",
            f"{cur['waist'][2]:+.3f}", int(sequencer.refused), f"{a.min():+.3f}", f"{a.max():+.3f}",
            f"{act_absmax:.3f}", act_sat, int(act_nan), f"{d.qpos[0]:+.3f}", f"{d.qpos[1]:+.3f}",
            f"{z:.3f}", f"{roll:+.3f}", f"{pitch:+.3f}",
            f"{yaw:+.3f}", n_foot, n_hand, f"{wq[0]:+.3f}", f"{wq[1]:+.3f}", f"{wq[2]:+.3f}",
        ])
        st = phase_stats.setdefault(sequencer.phase_name, {"n": 0, "zmin": 1e9, "pitch_max": 0.0,
                                                            "act_max": 0.0, "sat": 0, "hand": 0})
        st["n"] += 1
        st["zmin"] = min(st["zmin"], z)
        st["pitch_max"] = max(st["pitch_max"], abs(pitch))
        st["act_max"] = max(st["act_max"], act_absmax)
        st["sat"] = max(st["sat"], act_sat)
        st["hand"] = max(st["hand"], n_hand)

        if tick % 50 == 0:  # log 1 Hz
            print(f"[SIM] t={t:6.1f}s {sequencer.phase_name:<28s} stand={cur['stand']:.0f} "
                  f"cmd=[{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}] h={cur['h']:.2f} "
                  f"waist=[{cur['waist'][0]:+.2f},{cur['waist'][1]:+.2f},{cur['waist'][2]:+.2f}] "
                  f"| act_min={a.min():+.2f} act_max={a.max():+.2f} |act|max={act_absmax:.2f} sat={act_sat} "
                  f"z={z:.3f} pitch={pitch:+.3f} roll={roll:+.3f} foot_c={n_foot} hand_selfc={n_hand}", flush=True)

        # sécurité : chute -> arrêt d'urgence de la séquence
        if z < 0.30 or abs(roll) > 0.8 or abs(pitch) > 0.8:
            fallen = True
            print(f"[SIM] CHUTE détectée t={t:.1f}s z={z:.3f} roll={roll:+.2f} pitch={pitch:+.2f} "
                  f"phase={sequencer.phase_name} -> arrêt", flush=True)
            break

    csv_f.close()
    wall = time.time() - t0
    print(f"[SIM] fini : {tick} ticks policy ({tick * control_dt:.1f} s sim) en {wall:.1f} s wall "
          f"({tick * control_dt / max(wall, 1e-9):.1f}x temps réel)")
    print(f"[SIM] z_min global={min_z_seen:.3f} m | |action|max global={max_abs_act_seen:.3f} "
          f"| sat(|a|>{SAT_ACT_THRESH}) max={max_sat_seen}")
    if crouch_min_z is not None:
        print(f"[SIM] z_min pendant les phases P3 (crouch) = {crouch_min_z:.3f} m")
    print("[SIM] récap par phase :")
    for name, st in phase_stats.items():
        print(f"  {name:<28s} n={st['n']:4d} zmin={st['zmin']:.3f} |pitch|max={st['pitch_max']:.3f} "
              f"|act|max={st['act_max']:.2f} sat={st['sat']} hand_selfc={st['hand']}")
    print(f"[SIM] log CSV : {log_path}")
    return not fallen


def main():
    parser = argparse.ArgumentParser(description="Test headless crouch/locomotion lane RPL (sans manette)")
    parser.add_argument("--config", default="configs/rpl_lane_43dof.yaml")
    parser.add_argument("--scene", default="", help="surcharge xml_path (relatif à ce dossier ou absolu)")
    parser.add_argument("--mode", choices=["dry-run", "sim", "both"], default="both")
    parser.add_argument("--crouch-min", type=float, default=0.50, help="root height min cible (m) en phase 3")
    parser.add_argument("--max-sim-s", type=float, default=90.0)
    parser.add_argument("--log", default="/tmp/test_crouch_headless_log.csv")
    args = parser.parse_args()

    config_path, config, policy_path, xml_path = load_config_and_paths(args)
    print(f"[SCRIPT] config={config_path}")
    print(f"[SCRIPT] policy={policy_path}")
    print(f"[SCRIPT] scene={xml_path}")
    if args.mode in ("dry-run", "both"):
        ok_dry = run_dry_run(args, config, policy_path, xml_path)
    else:
        ok_dry = True
    ok_sim = True
    if args.mode in ("sim", "both"):
        ok_sim = run_sim(args, config, policy_path, xml_path)
    print("=" * 78)
    print(f"[SCRIPT] DIAGNOSTIC GLOBAL : dry-run={'OK' if ok_dry else 'ÉCHEC'} | sim={'OK' if ok_sim else 'CHUTE/ÉCHEC'}")
    print("=" * 78)
    return 0 if (ok_dry and ok_sim) else 1


if __name__ == "__main__":
    sys.exit(main())
