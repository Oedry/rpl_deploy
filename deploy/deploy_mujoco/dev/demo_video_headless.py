#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# CHANGEMENTS (hackathon vidéo démo RPL, 100 % ADDITIF) : demo_video_headless.py —
# nouveau harnais de RENDU VIDÉO headless pour la lane RPL :
#   - mode pilot : 10 s de sim rendus 1280x720 @ 30 fps -> mp4 h264 yuv420p,
#     mesure du temps de rendu (budget des runs 30 s) + vérification ffprobe.
#   - mode video : un run filmé 30 s (protocole M1.5 : spawn (0,0), vx=0.6,
#     500 Hz, chute si z<0.30 ou |roll/pitch|>0.8) avec caméra de suivi du torso
#     (derrière ~3.5 m, ~30 deg vers le bas), encodage mp4 + métriques JSON.
#     Variantes de caméra : track | lateral | fixed_end | track_pip (PiP depth
#     cam_front_depth 240x135 colormap viridis en bas à droite).
#   - mode test  : N runs (défaut 3) SANS vidéo, métriques seules, verdict
#     règle 3 : distance moyenne >= 80 % baseline (12.27 m) ET 0 chute.
#
# Aucun fichier existant n'est modifié : on importe RplLane (rpl_lane.py, lecture
# seule) et les helpers de test_crouch_and_locomotion_headless.py. La caméra de
# suivi est une MjvCamera FREE (lookat = torso_link) passée à Renderer.update_scene.
#
# Lancement (depuis deploy/deploy_mujoco) :
#   MUJOCO_GL=egl PYTHONPATH=../.. ~/rpl_deploy/venv/bin/python \
#     dev/demo_video_headless.py --mode pilot --out videos/pilot.mp4
#   MUJOCO_GL=egl PYTHONPATH=../.. ~/rpl_deploy/venv/bin/python \
#     dev/demo_video_headless.py --mode video --scene scene/rpl_terrain_29dof.xml \
#     --cam track --out videos/rpl_baseline.mp4
#   MUJOCO_GL=egl PYTHONPATH=../.. ~/rpl_deploy/venv/bin/python \
#     dev/demo_video_headless.py --mode test --scene scene/rpl_terrain_29dof_demo.xml --runs 3
# ---------------------------------------------------------------------------
import argparse
import csv
import json
import os
import shutil
import subprocess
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
os.environ["MUJOCO_GL"] = "egl"  # rendu headless requis (règle 4)

import cv2  # noqa: E402
import mujoco  # noqa: E402
import yaml  # noqa: E402

from rpl_lane import RPL_KD, RPL_KP, RplLane  # noqa: E402  (lecture seule)
from test_crouch_and_locomotion_headless import (  # noqa: E402
    build_joint_mapping,
    probe_gl,
    quat_to_rpy,
)

ROOT = LEGGED_GYM_ROOT_DIR
_DEPLOY_DIR = _DEPLOY
SCENE_DEFAULT = os.path.join(_DEPLOY, "scene", "rpl_terrain_29dof.xml")
CFG_RPL = os.path.join(_DEPLOY, "configs", "rpl_lane.yaml")
POLICY_RPL = os.path.join(_DEPLOY, "policies", "rpl_holosoma_model_19999.onnx")

# seuils de chute = ceux de test_all_moves_headless.py (ne rien inventer)
FALL_Z = 0.30
FALL_RP = 0.8
# critère de garde règle 3 : >= 80 % de la baseline M1.6 (+15.339 m) ET 0 chute
BASELINE_DX = 15.339
KEEP_FRAC = 0.80


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ffprobe_info(path):
    exe = shutil.which("ffprobe")
    if not exe or not os.path.exists(path):
        return None
    out = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration",
         "-of", "json", path],
        capture_output=True, text=True)
    try:
        j = json.loads(out.stdout)
        s = j["streams"][0]
        fps = s["r_frame_rate"]
        num, den = fps.split("/")
        return {"codec": s["codec_name"], "width": s["width"], "height": s["height"],
                "fps": round(float(num) / float(den), 3),
                "nb_frames": s.get("nb_frames"), "duration_s": round(float(j["format"]["duration"]), 3)}
    except Exception:
        return None


def make_free_cam(lookat, azimuth_deg, elevation_deg, distance):
    """MjvCamera FREE : lookat = position visée (torso), azimuth 180 = caméra
    derrière le robot (robot marche vers +X), élévation négative = plongeante."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat = np.asarray(lookat, dtype=np.float64)
    cam.azimuth = float(azimuth_deg)
    cam.elevation = float(elevation_deg)
    cam.distance = float(distance)
    return cam


class FfmpegWriter:
    """Encodeur pipe : frames RGB24 brutes -> mp4 h264 yuv420p."""

    def __init__(self, out_path, width, height, fps, ffmpeg_exe):
        self.out_path = out_path
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        self.proc = subprocess.Popen(
            [ffmpeg_exe, "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             "-preset", "veryfast", "-movflags", "+faststart",
             out_path],
            stdin=subprocess.PIPE)
        self.n_frames = 0

    def write(self, rgb):
        self.proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        self.n_frames += 1

    def close(self):
        self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg a quitté avec rc={rc} pour {self.out_path}")
        return ffprobe_info(self.out_path)


# ---------------------------------------------------------------------------
# Boucle commune (protocole M1.5, identique à test_rpl_singlecam_headless.run_rpl)
# ---------------------------------------------------------------------------
def run_once(args, scene_path, run_idx, video_writer=None, cam_mode="track"):
    sim_dt, decim = 0.002, 10
    control_dt = sim_dt * decim
    with open(CFG_RPL) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    m = mujoco.MjModel.from_xml_path(scene_path)
    d = mujoco.MjData(m)
    m.opt.timestep = sim_dt

    gl = probe_gl(m)
    if gl is None:
        raise RuntimeError("pas de contexte GL headless (MUJOCO_GL=egl requis)")
    lane = RplLane(POLICY_RPL, config, m, d)
    lane.spawn(d, float(config.get("spawn_z", 0.78)), (0.0, 0.0))
    mujoco.mj_forward(m, d)

    qposadr, dofadr, rpl_act = build_joint_mapping(m, 29)
    assert rpl_act is None, "scène 29 dof attendue (slices directes)"
    kps, kds = RPL_KP.copy(), RPL_KD.copy()

    # renderers vidéo (hors lane : la lane garde ses propres rendus depth 240x135)
    renderer = None
    depth_renderer = None
    if video_writer is not None:
        # framebuffer offscreen du modèle relevée EN MÉMOIRE (XML inchangé)
        m.vis.global_.offwidth = args.width
        m.vis.global_.offheight = args.height
        renderer = mujoco.Renderer(m, height=args.height, width=args.width)
        if cam_mode == "track_pip":
            depth_renderer = mujoco.Renderer(m, height=135, width=240)
            depth_renderer.enable_depth_rendering()
            cam_front = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "cam_front_depth")
            assert cam_front >= 0, "cam_front_depth absente de la scène"

    target = lane.default_angles.copy()
    cmd = np.array([args.vx, 0.0, 0.0], dtype=np.float32)
    n_ticks = int(round(args.duration / control_dt))
    log_dir = args.log_dir
    os.makedirs(log_dir, exist_ok=True)
    tag = f"{os.path.splitext(os.path.basename(scene_path))[0]}_{cam_mode}_run{run_idx}"
    csv_path = os.path.join(log_dir, f"{tag}.csv")
    csv_f = open(csv_path, "w", newline="")
    w = csv.writer(csv_f)
    w.writerow(["t", "x", "y", "z", "roll", "pitch", "yaw"])

    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    assert torso_id >= 0, "torso_link absent du modèle"

    x0 = float(d.qpos[0])
    zmin = 1e9
    rpmax = 0.0
    yabsmax = 0.0
    fallen = False
    fall_t = None
    counter = 0
    last_frame = -1
    t0 = time.time()
    render_s = 0.0
    n_rendered = 0
    print(f"[{tag}] scène={os.path.basename(scene_path)} cam={cam_mode} vx={args.vx} "
          f"dur={args.duration}s ({n_ticks} ticks policy)", flush=True)
    for tick in range(n_ticks):
        target = lane.step(d, cmd)  # 1 tick policy (50 Hz)
        for _ in range(decim):      # decim pas physiques (500 Hz)
            tau = (target - d.qpos[qposadr]) * kps - d.qvel[dofadr] * kds
            d.ctrl[:] = np.concatenate([np.zeros(m.nu - tau.shape[0]), tau])
            mujoco.mj_step(m, d)
            counter += 1
        t = counter * sim_dt
        r, p, yw = quat_to_rpy(d.qpos[3:7])
        z = float(d.qpos[2])
        x, y = float(d.qpos[0]), float(d.qpos[1])
        zmin = min(zmin, z)
        rpmax = max(rpmax, abs(r), abs(p))
        yabsmax = max(yabsmax, abs(y))
        w.writerow([f"{t:.3f}", f"{x:+.4f}", f"{y:+.4f}", f"{z:.3f}",
                    f"{r:+.3f}", f"{p:+.3f}", f"{yw:+.3f}"])

        if renderer is not None:
            frame_idx = int(t * args.fps)
            if frame_idx > last_frame:
                last_frame = frame_idx
                torso = d.body("torso_link").xpos
                if cam_mode == "track" or cam_mode == "track_pip":
                    # derrière le robot (~3.5 m), ~30 deg vers le bas
                    # (choix documenté : distance 3.5 m + elevation -30 deg
                    #  -> caméra à ~2.6 m de haut ; compromis 3-4 m / 30 deg)
                    cam = make_free_cam(torso, azimuth_deg=np.degrees(yw) + 180.0,
                                        elevation_deg=-30.0, distance=3.5)
                elif cam_mode == "lateral":
                    # suivi latéral : caméra sur le flanc (y négatif), suit le torso
                    cam = make_free_cam(torso, azimuth_deg=np.degrees(yw) - 90.0,
                                        elevation_deg=-8.0, distance=4.0)
                elif cam_mode == "fixed_end":
                    # plan large fixe sur la fin du parcours : le robot arrive
                    # vers la caméra (caméra côté +X, regarde vers -X)
                    cam = make_free_cam((args.fixed_x, 0.0, 0.8), azimuth_deg=0.0,
                                        elevation_deg=-6.0, distance=6.0)
                else:
                    raise ValueError(cam_mode)
                tr0 = time.time()
                renderer.update_scene(d, camera=cam)
                rgb = renderer.render()
                if depth_renderer is not None:
                    depth_renderer.update_scene(d, camera=cam_front)
                    dep = depth_renderer.render()
                    dep = np.clip(dep, 0.1, 2.0)
                    dep8 = ((dep - 0.1) / 1.9 * 255.0).astype(np.uint8)
                    pip = cv2.applyColorMap(dep8, cv2.COLORMAP_VIRIDIS)  # BGR
                    pip = cv2.cvtColor(pip, cv2.COLOR_BGR2RGB)
                    ph, pw = pip.shape[:2]
                    mh, mw = 6, 6
                    rgb[args.height - ph - mh:args.height - mh,
                        args.width - pw - mw:args.width - mw] = pip
                video_writer.write(rgb)
                render_s += time.time() - tr0
                n_rendered += 1

        if (tick + 1) % 50 == 0:
            print(f"[{tag}] t={t:5.1f}s x={x:+.2f} y={y:+.3f} z={z:.3f} r={r:+.3f} "
                  f"p={p:+.3f} frames={n_rendered}", flush=True)
        if z < FALL_Z or abs(r) > FALL_RP or abs(p) > FALL_RP:
            fallen = True
            fall_t = t
            print(f"[{tag}] CHUTE t={t:.1f}s z={z:.3f} r={r:+.2f} p={p:+.2f}", flush=True)
            break
    csv_f.close()

    x_fin = float(d.qpos[0])
    res = {
        "tag": tag, "scene": os.path.basename(scene_path), "cam": cam_mode,
        "vx": args.vx, "duration_s": args.duration,
        "dx_m": round(x_fin - x0, 3), "x_fin": round(x_fin, 3),
        "zmin": round(zmin, 3), "rpmax": round(rpmax, 3),
        "y_absmax": round(yabsmax, 3),
        "fallen": bool(fallen), "fall_t": fall_t,
        "wall_s": round(time.time() - t0, 1), "render_s": round(render_s, 1),
        "n_frames": n_rendered, "log": csv_path,
    }
    print(f"[{tag}] FIN dx={res['dx_m']:+.3f}m zmin={res['zmin']:.3f} rpmax={res['rpmax']:.3f} "
          f"fallen={fallen} wall={res['wall_s']}s render={res['render_s']}s frames={n_rendered}",
          flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description="Harnais vidéo démo RPL headless (pilot/video/test)")
    p.add_argument("--mode", default="video", choices=["pilot", "video", "test"])
    p.add_argument("--scene", default=SCENE_DEFAULT)
    p.add_argument("--cam", default="track",
                   choices=["track", "lateral", "fixed_end", "track_pip"])
    p.add_argument("--out", default=None, help="mp4 de sortie (modes pilot/video)")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--vx", type=float, default=0.6)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--fixed-x", type=float, default=14.5,
                   help="abscisse du lookat pour cam=fixed_end")
    p.add_argument("--log-dir", default="/tmp/rpl_demo")
    p.add_argument("--baseline-dx", type=float, default=BASELINE_DX)
    args = p.parse_args()

    if args.mode == "pilot":
        args.duration = 10.0
        args.out = args.out or os.path.join(_DEPLOY, "videos", "pilot.mp4")
    if args.mode in ("pilot", "video"):
        if not args.out:
            args.out = os.path.join(_DEPLOY, "videos", f"{args.mode}_{args.cam}.mp4")
        ffmpeg_exe = find_ffmpeg()
        if ffmpeg_exe is None:
            print("ÉCHEC : ffmpeg introuvable (ni PATH ni imageio-ffmpeg)", flush=True)
            return 2
        print(f"ffmpeg = {ffmpeg_exe}", flush=True)
        writer = FfmpegWriter(args.out, args.width, args.height, args.fps, ffmpeg_exe)
        t0 = time.time()
        res = run_once(args, args.scene, 0, video_writer=writer, cam_mode=args.cam)
        probe = writer.close()
        wall_total = time.time() - t0
        res["out"] = args.out
        res["ffprobe"] = probe
        res["wall_total_s"] = round(wall_total, 1)
        res["render_s_per_frame_ms"] = round(1000.0 * res["render_s"] / max(res["n_frames"], 1), 1)
        print(f"[PILOT/VIDEO] {res['out']} frames={res['n_frames']} "
              f"render={res['render_s']}s ({res['render_s_per_frame_ms']} ms/frame) "
              f"wall_total={res['wall_total_s']}s ffprobe={probe}", flush=True)
        metrics_path = os.path.splitext(args.out)[0] + ".metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(res, f, indent=2)
        print(f"métriques -> {metrics_path}", flush=True)
        return 0

    # mode test : N runs sans vidéo, verdict règle 3
    results = []
    for i in range(args.runs):
        results.append(run_once(args, args.scene, i, video_writer=None))
    dxs = [r["dx_m"] for r in results]
    n_falls = sum(1 for r in results if r["fallen"])
    mean_dx = float(np.mean(dxs))
    thresh = KEEP_FRAC * args.baseline_dx
    verdict = "PASS" if (mean_dx >= thresh and n_falls == 0) else "FAIL"
    summary = {"scene": os.path.basename(args.scene), "runs": results,
               "mean_dx_m": round(mean_dx, 3), "threshold_m": round(thresh, 3),
               "n_falls": n_falls, "verdict": verdict}
    print("=" * 78)
    print(f"TEST scène={summary['scene']} : mean_dx={mean_dx:.3f} m "
          f"(seuil {thresh:.3f} m = 80 % de {args.baseline_dx}) chutes={n_falls} "
          f"-> VERDICT {verdict}")
    for r in results:
        print(f"  run{r['tag'][-1]} dx={r['dx_m']:+.3f} zmin={r['zmin']:.3f} "
              f"rpmax={r['rpmax']:.3f} fallen={r['fallen']}")
    print("=" * 78)
    sp = os.path.join(args.log_dir, f"test_{os.path.splitext(os.path.basename(args.scene))[0]}.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"résumé -> {sp}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
