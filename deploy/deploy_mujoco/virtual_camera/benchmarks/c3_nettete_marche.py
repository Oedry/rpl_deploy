"""Mesure C.3 — netteté (variance du Laplacien) en marche vs à l'arrêt stabilisé.

NÉCESSITE un contexte GL : à exécuter dans le conteneur g1_simulation :

    docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm \
      g1_simulation python3 \
      deploy/deploy_mujoco/virtual_camera/benchmarks/c3_nettete_marche.py

Protocole : marche fastsac (réplique de la boucle run_sim, cf. C.2) dans la
scène scénario carton dégagé ; rendu head_camera toutes les 0.5 s sim pendant
la marche, puis après stabilisation (|v_bassin| < 0.05 m/s maintenu 1 s,
cf. C.2 : 5 images espacées de 0.5 s). Netteté = variance du Laplacien (cv2
si dispo, sinon gradient numpy équivalent, documenté). Sortie : stats +
images PNG dans reconstruction/exports/mesures/c3_nettete/.
"""

import os
import sys
import time

import numpy as np

DEPLOY_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, DEPLOY_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(DEPLOY_DIR))
sys.path.insert(0, REPO_ROOT)

import mujoco  # noqa: E402
import yaml  # noqa: E402

from utils.math_tools import pd_control  # noqa: E402
from fastsac_lane import FastsacLane  # noqa: E402
from ros2_sensors import G1ROS2Sensors  # noqa: E402

SCENE = os.path.join(DEPLOY_DIR, "scene", "scenario_carton_degage.xml")
OUT_DIR = os.path.normpath(os.path.join(REPO_ROOT, "reconstruction", "exports",
                                        "mesures", "c3_nettete"))
SEUIL_V = 0.05
DUREE_SEUIL_S = 1.0


def variance_laplacien(gray: np.ndarray) -> float:
    """Variance du Laplacien 4-voisins (équivalent cv2.Laplacian CV_64F)."""
    try:
        import cv2
        return float(cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F).var())
    except ImportError:
        g = gray.astype(np.float64)
        lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] \
            + g[1:-1, :-2] + g[1:-1, 2:]
        return float(lap.var())


def main():
    with open(os.path.join(DEPLOY_DIR, "configs", "fastsac_43dof.yaml")) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    pol = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", REPO_ROOT)

    m = mujoco.MjModel.from_xml_path(SCENE)
    m.opt.timestep = float(config["simulation_dt"])
    d = mujoco.MjData(m)

    sensors = G1ROS2Sensors.__new__(G1ROS2Sensors)
    sensors.m, sensors.d = m, d
    sensors.cam_name = "head_camera"
    sensors.cam_width, sensors.cam_height = 640, 480
    sensors.cam_rate_hz = 10.0
    sensors.cam_enabled = True
    if not sensors._setup_camera_rendering():
        print("[C3] ERREUR : rendu GL indisponible -> lancer en conteneur g1_simulation")
        sys.exit(2)

    lane = FastsacLane(pol, config, m, d)
    lane.spawn(d, float(config["spawn_z"]), (0.0, 0.0))
    target = lane.default_angles.copy().astype(np.float32)
    kps = np.array(config["kps"], dtype=np.float32)
    kds = np.array(config["kds"], dtype=np.float32)
    mp = lane.mapping
    qa, da, ci = mp.qpos_adr, mp.dof_adr, mp.ctrl_idx

    os.makedirs(OUT_DIR, exist_ok=True)

    def capture(tag, idx):
        rgb, depth_m = sensors.render_rgbd()
        gray = rgb.mean(axis=2).astype(np.uint8)
        s = variance_laplacien(gray)
        try:
            import cv2
            cv2.imwrite(os.path.join(OUT_DIR, f"{tag}_{idx}.png"),
                        np.ascontiguousarray(rgb[:, :, ::-1]))
        except ImportError:
            pass
        return s

    net_marche, net_stop = [], []
    t_sim, idx = 0.0, 0
    t_arrive, tstop, compteur = None, None, 0
    prochain_rendu = 0.0
    while t_sim < 30.0:
        cmd = np.array([0.2, 0.0, 0.0]) if float(d.qpos[0]) < 1.0 else np.zeros(3)
        if float(d.qpos[0]) >= 1.0 and t_arrive is None:
            t_arrive = t_sim
        target = lane.step(d, cmd)
        for _ in range(10):
            tau = pd_control(target, d.qpos[qa], kps, np.zeros_like(kds),
                             d.qvel[da], kds)
            d.ctrl[:] = 0.0
            ok = ci >= 0
            d.ctrl[ci[ok]] = tau[ok]
            mujoco.mj_step(m, d)
            t_sim += float(config["simulation_dt"])
        if t_sim >= prochain_rendu:
            s = capture("marche" if t_arrive is None else "transition", idx)
            if t_arrive is None:
                net_marche.append(s)
            idx += 1
            prochain_rendu = t_sim + 0.5
        if t_arrive is not None:
            v = float(np.hypot(d.qvel[0], d.qvel[1]))
            if v < SEUIL_V:
                compteur += 1
            else:
                compteur = 0
            if compteur >= int(DUREE_SEUIL_S / config["simulation_dt"] / 10):
                for k in range(5):
                    net_stop.append(capture("arret", k))
                    # 0.5 s sim entre captures d'arrêt
                    for _ in range(int(0.5 / config["simulation_dt"] / 10)):
                        target = lane.step(d, np.zeros(3))
                        for _ in range(10):
                            tau = pd_control(target, d.qpos[qa], kps,
                                             np.zeros_like(kds), d.qvel[da], kds)
                            d.ctrl[:] = 0.0
                            ok = ci >= 0
                            d.ctrl[ci[ok]] = tau[ok]
                            mujoco.mj_step(m, d)
                            t_sim += float(config["simulation_dt"])
                break

    print(f"[C3] marche   : n={len(net_marche)} netteté moyenne={np.mean(net_marche):.1f} "
          f"min={np.min(net_marche):.1f} max={np.max(net_marche):.1f}", flush=True)
    print(f"[C3] arrêt    : n={len(net_stop)} netteté moyenne={np.mean(net_stop):.1f} "
          f"min={np.min(net_stop):.1f} max={np.max(net_stop):.1f}", flush=True)
    print(f"[C3] ratio marche/arrêt = {np.mean(net_marche)/np.mean(net_stop):.3f} "
          f"-> images sauvegardées dans {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
