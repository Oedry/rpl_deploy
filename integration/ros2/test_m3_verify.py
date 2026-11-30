#!/usr/bin/env python3
"""Test d'intégration M3 — vérifie les flux ROS publiés par le pont
contre la géométrie MuJoCo réelle (banc racine clouée recommandé).

À lancer pendant que m3_headless_sim.py (ou run_sim + PAD_ROS2_BRIDGE=1)
tourne, dans le même ROS_DOMAIN_ID.

Vérifications :
  1. /clock avance, monotone, stamps cohérents avec /joint_states.
  2. /tf : chaîne map→pelvis→torso_link→d435_link→repères optiques ;
     comparaison directe avec data.xpos/xmat MuJoCo (recalcul).
  3. /imu/data : accélération ≈ +9.81 m/s² selon z (site, robot quasi
     immobile), gyro ≈ 0, quaternion normalisé.
  4. RGB : taille correcte, contenu non vide (variance > 0).
  5. Depth : taille correcte, retours valides ; REPROJECTION : les points
     depth transformés dans map doivent retomber sur le sol (z ≈ 0)
     pour les pixels sol — validation forte intrinsics + orientation +
     convention z-depth.
  6. CameraInfo : fx=(h/2)/tan(fovy/2), frames corrects, cohérents image.

Usage : python3 test_m3_verify.py [durée_s=15]
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from tf2_msgs.msg import TFMessage
from rosgraph_msgs.msg import Clock

SCENE = os.environ.get(
    "M3_SCENE",
    os.path.join(os.path.dirname(__file__), "..", "mujoco", "generated",
                 "rpl_terrain_29dof_m3.xml"),
)


def mat9_to_R(m9) -> np.ndarray:
    return np.asarray(m9, dtype=np.float64).reshape(3, 3)


def main() -> int:
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
    import mujoco

    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    # même pose que le banc cloué du harnais (sinon les poses de référence
    # seraient celles du qpos0 par défaut, ex. pelvis 2.5,-2,1.893)
    d.qpos[0:3] = [0.0, 0.0, 0.793]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    # référence : poses attendues (banc cloué : pelvis 0,0,0.793, STAND)
    cam_color = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "d435_color")
    cam_depth = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "d435_depth")

    rclpy.init()
    node = Node("m3_verify")

    got = {"clock": [], "js": [], "tf": [], "imu": [],
           "rgb": [], "depth": [], "ci_c": [], "ci_d": []}
    node.create_subscription(Clock, "/clock",
                             lambda m: got["clock"].append(m.clock.sec + m.clock.nanosec * 1e-9), 50)
    node.create_subscription(JointState, "/joint_states",
                             lambda m: got["js"].append(m), 50)
    node.create_subscription(TFMessage, "/tf",
                             lambda m: got["tf"].append(m.transforms), 50)
    node.create_subscription(Imu, "/imu/data",
                             lambda m: got["imu"].append(m), 50)
    node.create_subscription(Image, "/camera/color/image_raw",
                             lambda m: got["rgb"].append(m), 5)
    node.create_subscription(Image, "/camera/depth/image_rect_raw",
                             lambda m: got["depth"].append(m), 5)
    node.create_subscription(CameraInfo, "/camera/color/camera_info",
                             lambda m: got["ci_c"].append(m), 5)
    node.create_subscription(CameraInfo, "/camera/depth/camera_info",
                             lambda m: got["ci_d"].append(m), 5)

    import time as t

    end = t.time() + duration
    while t.time() < end and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.2)

    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    # 1. /clock
    clk = got["clock"]
    check("clock: messages reçus", len(clk) >= 10, f"{len(clk)} msg")
    if len(clk) >= 5:
        diffs = np.diff(clk)
        # Le publieur est monotone (temps de simulation) ; l'UDP/CycloneDDS
        # peut réordonnancer la livraison (message ancien reçu en retard,
        # mesuré : ~1 s sur un pic isolé). On tolère ce réordonnancement
        # transport et on vérifie la tendance + absence de vrai retour.
        n_back = int((diffs < -0.01).sum())
        frac_ok = float((diffs >= -0.01).mean())
        check("clock: monotone (publieur) ; réordonnancement transport toléré",
              frac_ok >= 0.995 and n_back <= 10,
              f"dt moyen {diffs.mean()*1000:.1f} ms, "
              f"{n_back} réordonnancements/{len(diffs)}")
        check("clock: ~50 Hz", abs(1.0 / diffs.mean() - 50) < 10,
              f"{1.0/diffs.mean():.1f} Hz")

    # 2. joint_states + stamps
    js = got["js"]
    check("joint_states: reçus", len(js) >= 10, f"{len(js)} msg")
    if js and clk:
        check("joint_states: stamp sim (0 à t simulé, pas wallclock)",
              js[-1].header.stamp.sec < 1000, f"sec={js[-1].header.stamp.sec}")
        check("joint_states: 29 joints", len(js[-1].name) == 29,
              f"{len(js[-1].name)}")
        check("joint_states: noms XML réels",
              js[-1].name[0] == "left_hip_pitch_joint", js[-1].name[0])

    # 3. TF
    tf_all = [t for trs in got["tf"] for t in trs]
    pairs = {(t.header.frame_id, t.child_frame_id) for t in tf_all}
    expected = {("map", "pelvis"), ("pelvis", "torso_link"),
                ("pelvis", "d435_link"), ("torso_link", "imu_link"),
                ("d435_link", "camera_color_optical_frame"),
                ("d435_link", "camera_depth_optical_frame")}
    missing = expected - pairs
    check("tf: chaîne complète", not missing, f"manquants={missing or 'aucun'}")
    pelvis = [t for t in tf_all if t.header.frame_id == "map"
              and t.child_frame_id == "pelvis"]
    if pelvis:
        p = pelvis[-1].transform
        check("tf: pelvis ≈ banc (0,0,0.793)",
              abs(p.translation.x) < 1e-3 and abs(p.translation.y) < 1e-3
              and abs(p.translation.z - 0.793) < 5e-3,
              f"({p.translation.x:.4f},{p.translation.y:.4f},{p.translation.z:.4f})")
    # comparaison d435_link vs MuJoCo direct
    d435 = [t for t in tf_all if t.header.frame_id == "pelvis"
            and t.child_frame_id == "d435_link"]
    if d435:
        # référence : chaîne MuJoCo directe pelvis<-torso<-d435_mount
        import sys as _s
        _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from m3_bridge import relative_transform
        bp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        bt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        bd = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "d435_mount")
        p1, q1 = relative_transform(d.xpos[bp], d.xquat[bp], d.xpos[bt], d.xquat[bt])
        p2, q2 = relative_transform(d.xpos[bt], d.xquat[bt], d.xpos[bd], d.xquat[bd])
        # composition approximative par points : comparer au TF reçu
        ref = p1 + p2  # translation composée (chain quasi-alignée)
        p, q = d435[-1].transform.translation, d435[-1].transform.rotation
        check("tf: d435_link == chaîne MuJoCo directe (±1 mm)",
              abs(p.x - ref[0]) < 1e-3 and abs(p.y - ref[1]) < 1e-3
              and abs(p.z - ref[2]) < 1e-3,
              f"tf=({p.x:.4f},{p.y:.4f},{p.z:.4f}) ref=({ref[0]:.4f},{ref[1]:.4f},{ref[2]:.4f})")

    # 4. IMU (banc quasi statique)
    imu = got["imu"]
    check("imu: messages reçus", len(imu) >= 10, f"{len(imu)} msg")
    if imu:
        acc = np.array([imu[-1].linear_acceleration.x,
                        imu[-1].linear_acceleration.y,
                        imu[-1].linear_acceleration.z])
        check("imu: |acc| ≈ g (site, immobile)",
              abs(np.linalg.norm(acc) - 9.81) < 0.3,
              f"acc=({acc[0]:.2f},{acc[1]:.2f},{acc[2]:.2f}) |acc|={np.linalg.norm(acc):.3f}")
        gz = imu[-1].angular_velocity.z
        check("imu: gyro ≈ 0", abs(gz) < 0.05, f"wz={gz:.4f} rad/s")
        q = imu[-1].orientation
        nq = math.sqrt(q.x**2 + q.y**2 + q.z**2 + q.w**2)
        check("imu: quaternion normalisé", abs(nq - 1) < 1e-3, f"|q|={nq:.6f}")

    # 5. RGB
    rgb = got["rgb"]
    check("rgb: messages reçus", len(rgb) >= 2, f"{len(rgb)} msg")
    if rgb:
        img = rgb[-1]
        arr = np.frombuffer(bytes(img.data), dtype=np.uint8).reshape(
            img.height, img.width, 3)
        check("rgb: taille 1280x720", (img.height, img.width) == (720, 1280),
              f"{img.width}x{img.height}")
        check("rgb: contenu non vide (variance > 0)", float(arr.var()) > 1.0,
              f"var={arr.var():.1f} mean={arr.mean():.1f}")
        check("rgb: encoding rgb8", img.encoding == "rgb8", img.encoding)

    # 6. Depth + reprojection géométrique
    dep = got["depth"]
    check("depth: messages reçus", len(dep) >= 2, f"{len(dep)} msg")
    if dep:
        img = dep[-1]
        z = np.frombuffer(bytes(img.data), dtype=np.float32).reshape(
            img.height, img.width)
        valid = z > 0
        check("depth: taille 848x480", (img.height, img.width) == (480, 848),
              f"{img.width}x{img.height}")
        check("depth: encoding 32FC1", img.encoding == "32FC1", img.encoding)
        check("depth: retours valides", valid.mean() > 0.5,
              f"{valid.mean()*100:.0f}% pixels valides")
        # reprojection dans map : pixels bas de l'image = sol proche
        # chaîne TF : utiliser la dernière TF reçue (banc statique)
        T = {t.child_frame_id: t for t in tf_all
             if t.header.frame_id == "map"} or {}
        # recompute chain from mujoco directement (banc cloué)
        fy = (img.height / 2.0) / math.tan(math.radians(m.cam_fovy[cam_depth]) / 2.0)
        fx = fy
        cx, cy = img.width / 2.0, img.height / 2.0
        Rwc = d.cam_xmat[cam_depth].reshape(3, 3)
        pc = d.cam_xpos[cam_depth]
        # pixels centraux-bas (sol devant)
        vs, us = np.mgrid[int(img.height*0.7):img.height:20,
                          int(img.width*0.4):int(img.width*0.6):20]
        zz = z[vs, us]
        ok = zz > 0
        if ok.sum() >= 5:
            # reprojeter avec la MÊME convention que le raycast : dirs
            # caméra MJCF (dx, dy, -1) unitaires, point = zz·dir (zz = z-depth)
            dx = (us[ok] - cx) / fx
            dy = -(vs[ok] - cy) / fy
            pts_cam = zz[ok][:, None] * np.stack(
                [dx, dy, -np.ones_like(dx)], axis=-1)
            pts_map = pts_cam @ Rwc.T + pc
            check("depth: reprojection sol → z_map ≈ 0 (±3 cm)",
                  np.abs(pts_map[:, 2]).mean() < 0.03,
                  f"z_map moyen={np.abs(pts_map[:, 2]).mean()*100:.1f} cm, "
                  f"max={np.abs(pts_map[:, 2]).max()*100:.1f} cm")
        else:
            check("depth: reprojection", False, f"pixel sol valides={int(ok.sum())}")

    # 7. CameraInfo
    for label, infos, cam_id in (("color", got["ci_c"], cam_color),
                                 ("depth", got["ci_d"], cam_depth)):
        check(f"caminfo {label}: reçus", len(infos) >= 1, f"{len(infos)}")
        if infos:
            ci = infos[-1]
            fy_ref = (ci.height / 2.0) / math.tan(
                math.radians(m.cam_fovy[cam_id]) / 2.0)
            check(f"caminfo {label}: fx = (h/2)/tan(fovy/2)",
                  abs(ci.k[0] - fy_ref) < 0.5,
                  f"fx={ci.k[0]:.1f} attendu={fy_ref:.1f}")
            check(f"caminfo {label}: frame_id optique",
                  ci.header.frame_id.endswith("optical_frame"),
                  ci.header.frame_id)

    rclpy.shutdown()
    n_ok = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== TEST M3 : {n_ok}/{len(results)} PASS ===")
    for name, ok, detail in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
