#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# CHANGEMENTS (suite M-D, 100 % ADDITIF) : dev/rpl_segments_headless.py —
# nouveau harnais headless pour les segments vidéo RPL (payload avant, marche
# arrière sur escaliers, mur policy seule, arrêt via gardien, terrain enrichi).
#
#   - importe RplLane (rpl_lane.py, LECTURE SEULE) + helpers de
#     test_crouch_and_locomotion_headless.py + FfmpegWriter/ffprobe/make_free_cam
#     de demo_video_headless.py (LECTURE SEULE) : aucun fichier existant modifié.
#   - extensions par rapport à demo_video_headless.run_once :
#       --vx négatif accepté tel quel (rpl_lane.step ne clampe pas vx, vérifié
#         règle 5 : auto-walk sur abs(vx)>1e-3, aucune borne vx>=0) ;
#       --spawn "x,y,z" (RplLane.spawn le supporte déjà) pour spawner après les
#         escaliers (marche arrière) ;
#       --guardian-stop : rejoue le MÉCANISME EXISTANT du repo (GARDIEN_NOTES.md) :
#         capteur head_camera (config camera_name), d_min = min bande lignes
#         360-420 / tiers central / 0.55<d<5.0 (mêmes constantes importées de
#         controllers/locomotion.py : CAM_X_CROP, seuil 0.8), puis bouton
#         BTN_STOP (A) simulé : target_cmd -> 0 avec la rampe slew_toward(RATE)
#         identique au pad, puis stance forcée stand=0 (comme le watchdog
#         autonome _stand_forced). Le gardien ne fait QUE réduire les consignes.
#   - cam track_pip_head : PiP = profondeur de la caméra gardienne head_camera
#     (640x480) en bas à droite, pour voir l'obstacle ET l'arrêt dans la depth.
#
# Lancement (depuis deploy/deploy_mujoco) :
#   MUJOCO_GL=egl PYTHONPATH=../.. ~/rpl_deploy/venv/bin/python \
#     dev/rpl_segments_headless.py --mode test --scene scene/X.xml --runs 3
# ---------------------------------------------------------------------------
import argparse
import csv
import json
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
os.environ["MUJOCO_GL"] = "egl"

import cv2  # noqa: E402
import mujoco  # noqa: E402
import yaml  # noqa: E402

from rpl_lane import RPL_KD, RPL_KP, RplLane  # noqa: E402  (lecture seule)
from test_crouch_and_locomotion_headless import (  # noqa: E402
    build_joint_mapping,
    probe_gl,
    quat_to_rpy,
)
# Mécanisme gardien EXISTANT, importé tel quel (lecture seule) — voir GARDIEN_NOTES.md
from controllers.locomotion import CAM_X_CROP, RATE  # noqa: E402
from utils.math_tools import slew_toward  # noqa: E402
from demo_video_headless import (  # noqa: E402  (lecture seule)
    FfmpegWriter,
    find_ffmpeg,
    ffprobe_info,
    make_free_cam,
)

ROOT = LEGGED_GYM_ROOT_DIR
CFG_RPL = os.path.join(_DEPLOY, "configs", "rpl_lane.yaml")
POLICY_RPL = os.path.join(_DEPLOY, "policies", "rpl_holosoma_model_19999.onnx")

FALL_Z = 0.30
FALL_RP = 0.8
BASELINE_DX = 15.339
KEEP_FRAC = 0.80
D_MIN_ALERT = 0.8  # seuil existant controllers/locomotion.py:358 (d_min < 0.8)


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
    sx, sy, sz = (float(v) for v in args.spawn.split(","))
    lane.spawn(d, sz, (sx, sy))
    mujoco.mj_forward(m, d)

    qposadr, dofadr, rpl_act = build_joint_mapping(m, 29)
    assert rpl_act is None, "scène 29 dof attendue (slices directes)"
    kps, kds = RPL_KP.copy(), RPL_KD.copy()

    renderer = None
    pip_renderer = None
    head_renderer = None
    if video_writer is not None:
        m.vis.global_.offwidth = args.width
        m.vis.global_.offheight = args.height
        renderer = mujoco.Renderer(m, height=args.height, width=args.width)
        if cam_mode in ("track_pip", "track_pip_head"):
            pip_renderer = mujoco.Renderer(m, height=135, width=240)
            pip_renderer.enable_depth_rendering()
            cam_name = "head_camera" if cam_mode == "track_pip_head" else "cam_front_depth"
            cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            assert cam_id >= 0, f"{cam_name} absente de la scène"
    if args.guardian_stop:
        head_renderer = mujoco.Renderer(m, height=480, width=640)
        head_renderer.enable_depth_rendering()
        head_cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
        assert head_cam >= 0, "head_camera absente de la scène (gardien)"

    target = lane.default_angles.copy()
    cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    target_cmd = np.array([args.vx, 0.0, 0.0], dtype=np.float32)
    n_ticks = int(round(args.duration / control_dt))
    os.makedirs(args.log_dir, exist_ok=True)
    tag = f"{os.path.splitext(os.path.basename(scene_path))[0]}_{cam_mode}_run{run_idx}"
    csv_path = os.path.join(args.log_dir, f"{tag}.csv")
    csv_f = open(csv_path, "w", newline="")
    w = csv.writer(csv_f)
    w.writerow(["t", "x", "y", "z", "roll", "pitch", "yaw", "vx_cmd", "d_min", "stop"])

    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    assert torso_id >= 0

    x0 = float(d.qpos[0])
    zmin, rpmax, yabsmax = 1e9, 0.0, 0.0
    fallen, fall_t = False, None
    counter = 0
    last_frame = -1
    t0 = time.time()
    render_s = 0.0
    n_rendered = 0
    # état gardien (mécanisme existant, BTN_STOP simulé quand d_min < 0.8)
    stop_triggered = False
    x_stop, d_min_stop, t_stop = None, None, None
    stand_since = None
    stance_s = 0.0
    d_min_now = float("nan")
    print(f"[{tag}] scène={os.path.basename(scene_path)} cam={cam_mode} vx={args.vx} "
          f"spawn=({sx},{sy},{sz}) guardian_stop={args.guardian_stop} dur={args.duration}s",
          flush=True)
    for tick in range(n_ticks):
        # --- gardien : d_min sur head_camera, mêmes constantes que locomotion.py ---
        if args.guardian_stop and head_renderer is not None:
            head_renderer.update_scene(d, camera="head_camera")
            depth = head_renderer.render()
            w_full = depth.shape[1]
            x_crop = int(w_full * CAM_X_CROP)
            depth_c = depth[:, x_crop:w_full - x_crop] if x_crop > 0 else depth
            band = depth_c[360:420, depth_c.shape[1] // 3: 2 * depth_c.shape[1] // 3]
            valid = band[(band > 0.55) & (band < 5.0)]
            if valid.size > 0:
                d_min_now = float(valid.min())
            if not stop_triggered and d_min_now < D_MIN_ALERT:
                # bouton A (BTN_STOP) simulé : cible -> 0, la rampe découpe (comme le pad)
                stop_triggered = True
                target_cmd[:] = 0.0
                x_stop = float(d.qpos[0])
                d_min_stop = d_min_now
                t_stop = counter * sim_dt
                print(f"[{tag}] [GARDIEN] d_min={d_min_now:.2f} < {D_MIN_ALERT} m "
                      f"-> BTN_STOP (A) simulé, slew RATE, x={x_stop:.3f}", flush=True)
        # slew identique au pad (controllers/locomotion.py:617) — uniquement quand
        # le gardien a déclenché l'arrêt (BTN_STOP) ; sinon cmd = consigne directe,
        # STRICTEMENT comme demo_video_headless.run_once (pas de rampe au départ).
        if args.guardian_stop:
            cmd[:] = slew_toward(cmd, target_cmd, RATE, control_dt)
        else:
            cmd[:] = target_cmd
        stand = None
        if stop_triggered:
            if float(np.max(np.abs(cmd))) < 0.01:
                if stand_since is None:
                    stand_since = counter * sim_dt
                    print(f"[{tag}] [GARDIEN] cmd≈0 -> stance forcée (stand=0, "
                          f"comme watchdog autonome) t={stand_since:.1f}s", flush=True)
                stand = 0.0
                stance_s = counter * sim_dt - stand_since
        target = lane.step(d, cmd, stand=stand)
        for _ in range(decim):
            tau = (target - d.qpos[qposadr]) * kps - d.qvel[dofadr] * kds
            d.ctrl[:] = np.concatenate([np.zeros(m.nu - tau.shape[0]), tau])
            mujoco.mj_step(m, d)
            counter += 1
        t = counter * sim_dt
        r, p, yw = quat_to_rpy(d.qpos[3:7])
        z, x, y = float(d.qpos[2]), float(d.qpos[0]), float(d.qpos[1])
        zmin = min(zmin, z)
        rpmax = max(rpmax, abs(r), abs(p))
        yabsmax = max(yabsmax, abs(y))
        w.writerow([f"{t:.3f}", f"{x:+.4f}", f"{y:+.4f}", f"{z:.3f}",
                    f"{r:+.3f}", f"{p:+.3f}", f"{yw:+.3f}",
                    f"{cmd[0]:+.3f}", f"{d_min_now:.3f}", int(stop_triggered)])

        if renderer is not None:
            frame_idx = int(t * args.fps)
            if frame_idx > last_frame:
                last_frame = frame_idx
                torso = d.body("torso_link").xpos
                cam = make_free_cam(torso, azimuth_deg=np.degrees(yw) + 180.0,
                                    elevation_deg=-30.0, distance=3.5)
                tr0 = time.time()
                renderer.update_scene(d, camera=cam)
                rgb = renderer.render()
                if pip_renderer is not None:
                    pip_cam = "head_camera" if cam_mode == "track_pip_head" else "cam_front_depth"
                    pip_renderer.update_scene(d, camera=pip_cam)
                    dep = pip_renderer.render()
                    if pip_cam == "head_camera":
                        dep = cv2.resize(dep, (240, 135), interpolation=cv2.INTER_CUBIC)
                    dep = np.clip(dep, 0.1, 2.0)
                    dep8 = ((dep - 0.1) / 1.9 * 255.0).astype(np.uint8)
                    pip = cv2.applyColorMap(dep8, cv2.COLORMAP_VIRIDIS)
                    pip = cv2.cvtColor(pip, cv2.COLOR_BGR2RGB)
                    ph, pw = pip.shape[:2]
                    rgb[args.height - ph - 6:args.height - 6,
                        args.width - pw - 6:args.width - 6] = pip
                video_writer.write(rgb)
                render_s += time.time() - tr0
                n_rendered += 1

        if (tick + 1) % 50 == 0:
            print(f"[{tag}] t={t:5.1f}s x={x:+.2f} y={y:+.3f} z={z:.3f} cmd_vx={cmd[0]:+.2f} "
                  f"d_min={d_min_now:.2f} stop={stop_triggered} frames={n_rendered}", flush=True)
        if z < FALL_Z or abs(r) > FALL_RP or abs(p) > FALL_RP:
            fallen = True
            fall_t = t
            print(f"[{tag}] CHUTE t={t:.1f}s z={z:.3f} r={r:+.2f} p={p:+.2f}", flush=True)
            break
    csv_f.close()

    x_fin = float(d.qpos[0])
    res = {
        "tag": tag, "scene": os.path.basename(scene_path), "cam": cam_mode,
        "vx": args.vx, "duration_s": args.duration, "spawn": args.spawn,
        "guardian_stop": args.guardian_stop,
        "dx_m": round(x_fin - x0, 3), "x_fin": round(x_fin, 3),
        "zmin": round(zmin, 3), "rpmax": round(rpmax, 3), "y_absmax": round(yabsmax, 3),
        "fallen": bool(fallen), "fall_t": fall_t,
        "stop_triggered": bool(stop_triggered), "x_stop": x_stop,
        "d_min_stop": d_min_stop, "t_stop": t_stop, "stance_s": round(stance_s, 2),
        "wall_s": round(time.time() - t0, 1), "render_s": round(render_s, 1),
        "n_frames": n_rendered, "log": csv_path,
    }
    print(f"[{tag}] FIN dx={res['dx_m']:+.3f}m zmin={res['zmin']:.3f} rpmax={res['rpmax']:.3f} "
          f"fallen={fallen} stop={stop_triggered} x_stop={x_stop} stance={stance_s:.1f}s "
          f"wall={res['wall_s']}s frames={n_rendered}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description="Segments vidéo RPL headless (suite M-D)")
    p.add_argument("--mode", default="test", choices=["test", "video"])
    p.add_argument("--scene", required=True)
    p.add_argument("--cam", default="track", choices=["track", "track_pip", "track_pip_head"])
    p.add_argument("--out", default=None)
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--vx", type=float, default=0.6)
    p.add_argument("--spawn", default="0.0,0.0,0.78", help="x,y,z")
    p.add_argument("--guardian-stop", action="store_true",
                   help="arrêt via mécanisme gardien existant (d_min head_camera < 0.8 -> BTN_STOP)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--log-dir", default="/tmp/rpl_segments")
    p.add_argument("--baseline-dx", type=float, default=BASELINE_DX)
    args = p.parse_args()
    if not os.path.isabs(args.scene):
        args.scene = os.path.join(_DEPLOY, args.scene)

    if args.mode == "video":
        args.out = args.out or os.path.join(_DEPLOY, "videos", f"segment_{args.cam}.mp4")
        ffmpeg_exe = find_ffmpeg()
        if ffmpeg_exe is None:
            print("ÉCHEC : ffmpeg introuvable", flush=True)
            return 2
        writer = FfmpegWriter(args.out, args.width, args.height, args.fps, ffmpeg_exe)
        res = run_once(args, args.scene, 0, video_writer=writer, cam_mode=args.cam)
        probe = writer.close()
        res["out"] = args.out
        res["ffprobe"] = probe
        print(f"[VIDEO] {res['out']} frames={res['n_frames']} ffprobe={probe}", flush=True)
        with open(os.path.splitext(args.out)[0] + ".metrics.json", "w") as f:
            json.dump(res, f, indent=2)
        return 0

    results = [run_once(args, args.scene, i, video_writer=None) for i in range(args.runs)]
    dxs = [r["dx_m"] for r in results]
    n_falls = sum(1 for r in results if r["fallen"])
    mean_dx = float(np.mean(dxs))
    thresh = KEEP_FRAC * args.baseline_dx
    if args.guardian_stop:
        n_stop = sum(1 for r in results if r["stop_triggered"])
        ok_stance = all(r["stance_s"] >= 5.0 for r in results if r["stop_triggered"])
        verdict = "PASS" if (n_falls == 0 and n_stop == args.runs and ok_stance) else "FAIL"
        crit = f"{n_stop}/{args.runs} arrêts d_min<{D_MIN_ALERT} m, stance>=5 s, 0 chute"
    else:
        verdict = "PASS" if (mean_dx >= thresh and n_falls == 0) else "FAIL"
        crit = f"mean_dx>={thresh:.3f} m (80 % de {args.baseline_dx}) ET 0 chute"
    summary = {"scene": os.path.basename(args.scene), "vx": args.vx, "spawn": args.spawn,
               "guardian_stop": args.guardian_stop, "runs": results,
               "mean_dx_m": round(mean_dx, 3), "threshold_m": round(thresh, 3),
               "n_falls": n_falls, "verdict": verdict, "critere": crit}
    print("=" * 78)
    print(f"TEST scène={summary['scene']} vx={args.vx} spawn={args.spawn} : "
          f"mean_dx={mean_dx:.3f} chutes={n_falls} | {crit} -> VERDICT {verdict}")
    for r in results:
        print(f"  run{r['tag'][-1]} dx={r['dx_m']:+.3f} fallen={r['fallen']} "
              f"stop={r['stop_triggered']} x_stop={r['x_stop']} stance={r['stance_s']}s")
    print("=" * 78)
    sp = os.path.join(args.log_dir, f"test_{os.path.splitext(os.path.basename(args.scene))[0]}.json")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"résumé -> {sp}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
