"""Mesure C.2 — marche fastsac headless (réplique de la boucle run_sim.py, sans GL).

Réproduit exactement la chaîne de commande de run_sim.py en format fastsac :
  policy tick 50 Hz (FastsacLane.step) -> body_target (29) ->
  pd_control (utils/math_tools) -> ctrl via mapping rpl_actuators PAR NOM ->
  10 pas physiques 500 Hz.
Équivalent open-loop de PAD_STAIR_TEST=1 PAD_TEST_VX=<vx> : cmd constant
jusqu'à ce que le bassin atteigne x cible, puis cmd=0 (stance fastsac) et
mesure du délai de stabilisation.

Critère de stabilisation (documenté) : vitesse linéaire du bassin
|v_xy| < 0.05 m/s maintenue 1.0 s consécutifs (2 s sim max d'attente après
arrivée non requise), plafond 20 s sim de phase d'arrêt. NOTE (mesure préalable,
voir rapport) : à vx=0.5 m/s, la stance fastsac post-marche ne s'arrête JAMAIS
(dérive résiduelle ~0.18 m/s) ; à vx<=0.3 l'arrêt est obtenu. Le protocole
s'exécute donc à --vx 0.3 (et 0.2 en contre-vérification). Sortie : JSON +
tableau console.

Usage :
  python3 virtual_camera/benchmarks/mesure_marche_fastsac.py \
      --cibles 1.0,1.5,2.0 --reps 5 --vx 0.5 \
      --out reconstruction/exports/mesures/c2_marche.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

DEPLOY_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, DEPLOY_DIR)

import mujoco  # noqa: E402
import yaml  # noqa: E402

from utils.math_tools import pd_control  # noqa: E402
from fastsac_lane import FastsacLane  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(DEPLOY_DIR))
os.sys.path.insert(0, REPO_ROOT)
from legged_gym import LEGGED_GYM_ROOT_DIR  # noqa: E402

SEUIL_V = 0.05        # m/s : vitesse linéaire du bassin considérée nulle
DUREE_SEUIL_S = 1.0   # s : durée de maintien du seuil
TIMEOUT_SETTLE_S = 20.0
SIM_TIME_EPS = 1e-9


def charger(DEPLOY):
    cfg_path = os.path.join(DEPLOY, "configs", "fastsac_43dof.yaml")
    with open(cfg_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    xml = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    policy = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    return config, xml, policy


def rpy(quat_wxyz):
    w, x, y, z = quat_wxyz
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


def un_run(lane, m, config, cible_x, vx):
    """Une répétition : spawn, marche jusqu'à cible, stance, stabilisation."""
    d = mujoco.MjData(m)
    m.opt.timestep = float(config["simulation_dt"])
    decim = int(config["control_decimation"])
    kps = np.array(config["kps"], dtype=np.float32)
    kds = np.array(config["kds"], dtype=np.float32)
    mapping = lane.mapping
    qpos_adr, dof_adr, ctrl_idx = mapping.qpos_adr, mapping.dof_adr, mapping.ctrl_idx

    lane.spawn(d, float(config["spawn_z"]), (0.0, 0.0))
    target = lane.default_angles.copy().astype(np.float32)

    t_sim = 0.0
    t_wall_0 = time.perf_counter()
    arrive = False
    t_arrive = None
    t_settle = None
    compteur_seuil = 0

    max_ticks = int(60.0 / (config["simulation_dt"] * decim))  # 60 s sim max
    tick = 0
    while tick < max_ticks:
        # ---- tick policy (50 Hz)
        # cmd=0 dès que la cible est atteinte (tick de franchissement inclus) :
        # à vx>=0.3 l'arrêt post-marche est bistable (voir rapport C.2), le moindre
        # détail de la séquence de commande change l'issue.
        cmd = np.array([vx, 0.0, 0.0]) if float(d.qpos[0]) < cible_x else np.zeros(3)
        if not arrive and float(d.qpos[0]) >= cible_x:
            arrive = True
            t_arrive = t_sim
        target = lane.step(d, cmd)
        # ---- 10 pas physiques 500 Hz
        for _ in range(decim):
            tau = pd_control(target, d.qpos[qpos_adr], kps,
                             np.zeros_like(kds), d.qvel[dof_adr], kds)
            d.ctrl[:] = 0.0
            ok = ctrl_idx >= 0
            d.ctrl[ctrl_idx[ok]] = tau[ok]
            mujoco.mj_step(m, d)
            t_sim += float(config["simulation_dt"])
        tick += 1

        if arrive:
            v_lin = float(np.hypot(d.qvel[0], d.qvel[1]))
            if v_lin < SEUIL_V:
                compteur_seuil += 1
            else:
                compteur_seuil = 0
            if compteur_seuil >= int(DUREE_SEUIL_S / config["simulation_dt"] / decim):
                t_settle = t_sim - t_arrive
                break
            if t_sim - t_arrive > TIMEOUT_SETTLE_S:
                t_settle = None
                break

    t_wall = time.perf_counter() - t_wall_0
    roll, pitch, yaw = rpy(d.qpos[3:7])
    return {
        "cible_x": cible_x,
        "arrive": arrive,
        "x": float(d.qpos[0]), "y": float(d.qpos[1]),
        "z": float(d.qpos[2]), "roll": roll, "pitch": pitch, "yaw": yaw,
        "surplus_x": float(d.qpos[0]) - cible_x,
        "v_finale": float(np.hypot(d.qvel[0], d.qvel[1])),
        "w_finale": float(np.linalg.norm(d.qvel[3:6])),
        "stabilise": t_settle is not None,
        "t_marche_sim_s": t_arrive,
        "t_stab_sim_s": t_settle,
        "t_sim_total_s": t_sim,
        "t_wall_s": t_wall,
        "rtf": t_sim / max(t_wall, SIM_TIME_EPS),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cibles", default="1.0,1.5,2.0")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    config, xml_path, policy_path = charger(DEPLOY_DIR)
    m = mujoco.MjModel.from_xml_path(xml_path)
    lane = FastsacLane(policy_path, config, m, mujoco.MjData(m))

    cibles = [float(c) for c in args.cibles.split(",")]
    resultats = []
    for cible in cibles:
        for rep in range(args.reps):
            r = un_run(lane, m, config, cible, args.vx)
            r["rep"] = rep
            resultats.append(r)
            stab = "NON STABILISE" if not r["stabilise"] else f"{r['t_stab_sim_s']:.2f}s"
            print(f"[C2] cible={cible:.1f} rep={rep} : x={r['x']:.3f} (surplus {r['surplus_x']:+.3f}) "
                  f"y={r['y']:.3f} yaw={r['yaw']:+.4f} z={r['z']:.3f} "
                  f"marche={r['t_marche_sim_s']:.2f}s stab={stab} RTF={r['rtf']:.2f}", flush=True)

    # Dispersion par cible
    resume = {}
    for cible in cibles:
        rs = [r for r in resultats if r["cible_x"] == cible and r["arrive"]]
        if not rs:
            resume[str(cible)] = {"note": "aucune répétition arrivée"}
            continue
        def pms(key):
            v = np.array([r[key] for r in rs])
            return {"moyenne": float(v.mean()), "min": float(v.min()),
                    "max": float(v.max()), "ecart_type": float(v.std())}
        stabs = [r["t_stab_sim_s"] for r in rs if r["t_stab_sim_s"] is not None]
        resume[str(cible)] = {
            "n": len(rs),
            "x": pms("x"), "y": pms("y"), "z": pms("z"),
            "yaw": pms("yaw"), "roll": pms("roll"), "pitch": pms("pitch"),
            "surplus_x": pms("surplus_x"),
            "stabilise_n": len(stabs),
            "t_stab_sim_s": {"moyenne": float(np.mean(stabs)) if stabs else None,
                             "min": float(min(stabs)) if stabs else None,
                             "max": float(max(stabs)) if stabs else None},
            "rtf": pms("rtf"),
        }
        print(f"[C2] cible {cible} m : dispersion x=±{resume[str(cible)]['x']['ecart_type']*1000:.1f} mm "
              f"y=±{resume[str(cible)]['y']['ecart_type']*1000:.1f} mm "
              f"yaw=±{np.degrees(resume[str(cible)]['yaw']['ecart_type']):.3f} deg "
              f"surplus x={resume[str(cible)].get('surplus_x', {}).get('moyenne', float('nan')):+.3f} m", flush=True)

    sortie = {
        "description": "C.2 marche fastsac headless, cmd open-loop vx=0.5 puis stance",
        "seuil_stabilisation": {"vitesse_lineaire_bassin": SEUIL_V,
                                 "duree_maintien_s": DUREE_SEUIL_S,
                                 "timeout_s": TIMEOUT_SETTLE_S},
        "vx": args.vx, "cibles": cibles, "reps": args.reps,
        "resume_par_cible": resume,
        "runs": resultats,
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(sortie, f, indent=2)
        print(f"[C2] JSON -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
