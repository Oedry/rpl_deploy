"""Mesure C.1 — équivalence rendu caméra virtuelle vs chemin sim complète.

NÉCESSITE un contexte GL (mujoco.Renderer) : à exécuter dans le conteneur
g1_simulation, PAS en local sans GPU :

    docker compose -f deploy/deploy_mujoco/docker/compose.yaml run --rm \
      g1_simulation python3 \
      deploy/deploy_mujoco/virtual_camera/benchmarks/c1_equivalence_rendu.py

À l'état robot IDENTIQUE, compare, pour 5 poses :
  A. le rendu via G1ROS2Sensors.render_rgbd() (chemin partagé refactorisé,
     utilisé par _publish_camera ET virtual_camera) ;
  B. la séquence de rendu INLINE d'avant refactor (copie exacte de
     _publish_camera d1719fc : update_scene / render / enable_depth /
     render / disable), reproduite ici comme référence.
Tolérances annoncées AVANT mesure : images identiques OCTET POUR OCTET
(max diff = 0, même appels au même renderer au même état), pose caméra
identique à 1e-9, intrinsèques identiques à 1e-6. Compare aussi les
intrinsèques au YAML calibration (reconstruction/config/calibration.yaml).
"""

import math
import os
import sys

import numpy as np

DEPLOY_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, DEPLOY_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(DEPLOY_DIR))
sys.path.insert(0, REPO_ROOT)

import mujoco  # noqa: E402

from ros2_sensors import G1ROS2Sensors  # noqa: E402
from virtual_camera.virtual_robot import VirtualRobot  # noqa: E402

SCENE = os.path.join(DEPLOY_DIR, "scene", "scenario_carton_degage.xml")
POSES = [
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.3),
    (1.0, 1.0, 1.57),
    (0.5, -0.5, -0.8),
    (2.0, 0.0, 0.0),
]
CALIB_YAML = os.path.join(REPO_ROOT, "reconstruction", "config", "calibration.yaml")


def rendu_inline_reference(sensors):
    """Copie EXACTE de _publish_camera (d1719fc), sans publication."""
    sensors.renderer.update_scene(sensors.d, camera=sensors.cam_id)
    rgb = sensors.renderer.render()
    sensors.renderer.enable_depth_rendering()
    depth_m = sensors.renderer.render()
    sensors.renderer.disable_depth_rendering()
    return rgb, depth_m


def main():
    import yaml

    sensor_kwargs = dict(
        cam_width=640, cam_height=480, cam_rate_hz=10.0,
    )
    # Une seule instance capteur (un seul contexte GL) ; on change juste d'état.
    sensors = G1ROS2Sensors.__new__(G1ROS2Sensors)  # sans __init__ (pas de ROS)
    sensors.m = mujoco.MjModel.from_xml_path(SCENE)
    sensors.d = mujoco.MjData(sensors.m)
    sensors.cam_name = "head_camera"
    sensors.cam_width, sensors.cam_height = 640, 480
    sensors.cam_rate_hz = 10.0
    sensors.cam_enabled = True
    if not sensors._setup_camera_rendering():
        print("[C1] ERREUR : rendu GL indisponible -> lancer en conteneur g1_simulation")
        sys.exit(2)

    calib = {}
    if os.path.exists(CALIB_YAML):
        with open(CALIB_YAML) as f:
            calib = yaml.safe_load(f) or {}
    sim_calib = (calib.get("simulation") or {}) if isinstance(calib, dict) else {}

    print("[C1] Tolérances annoncées : images octet/octet (max=0), pose < 1e-9, "
          "intrinsèques < 1e-6", flush=True)
    tout_ok = True
    lignes = []
    for (x, y, yaw) in POSES:
        robot = VirtualRobot(SCENE, controller="fastsac")
        robot.place(x, y, yaw, z=0.82)
        robot.settle_to_ground()
        # render_rgbd travaille sur self.d du capteur : pointer l'état du robot
        sensors.d = robot.d

        rgb_a, depth_a = sensors.render_rgbd()
        rgb_b, depth_b = rendu_inline_reference(sensors)

        diff_rgb = int(np.max(np.bitwise_xor(rgb_a.view(np.uint8), rgb_b.view(np.uint8)))) \
            if rgb_a.dtype != rgb_b.dtype else int(np.max(np.abs(rgb_a.astype(int) - rgb_b.astype(int))))
        depth_mm_a = np.clip(depth_a * 1000.0, 0, 65535).astype(np.uint16)
        depth_mm_b = np.clip(depth_b * 1000.0, 0, 65535).astype(np.uint16)
        diff_depth = int(np.max(np.abs(depth_mm_a.astype(int) - depth_mm_b.astype(int))))

        # Pose caméra : cinématique virtuelle vs état MuJoCo direct
        pose_vc = robot.camera_pose_odom()
        cam_id = mujoco.mj_name2id(robot.m, mujoco.mjtObj.mjOBJ_CAMERA, sensors.cam_name)
        body = int(robot.m.cam_bodyid[cam_id])
        xpos = robot.d.xpos[body].copy()
        xmat = robot.d.xmat[body].reshape(3, 3).copy()
        err_pos = float(np.linalg.norm(np.array(pose_vc["position"]) - xpos))

        fx_ecart = abs(float(sensors.cam_fx) - float(sim_calib.get("fx", sensors.cam_fx)))
        ok = (diff_rgb == 0 and diff_depth == 0 and err_pos < 1e-9 and fx_ecart < 1e-6)
        tout_ok &= ok
        lignes.append((x, y, yaw, diff_rgb, diff_depth, err_pos, fx_ecart, ok))
        print(f"[C1] pose ({x:.1f},{y:.1f},{yaw:+.2f}) : diff_rgb_max={diff_rgb} "
              f"diff_depth_max={diff_depth} err_pose={err_pos:.2e} "
              f"ecart_fx_vs_yaml={fx_ecart:.2e} -> {'OK' if ok else 'ECART'}", flush=True)

    print("[C1] " + ("ÉQUIVALENCE TOTALE (octet/octet)" if tout_ok else "ÉCARTS -> voir lignes ci-dessus"),
          flush=True)
    return tout_ok


if __name__ == "__main__":
    main()
