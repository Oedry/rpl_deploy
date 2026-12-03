#!/usr/bin/env python3
# PROVENANCE (mission M-PACK) : runner UNIQUE du package teleop_min (100 % nouveau),
# dérivé de rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4
#   deploy/deploy_real/run_real.py (point d'entrée) — réduit au strict minimum :
#   lane unique fastsac, deux modes --sim / --robot.
#
# Usage :
#   python teleop_min/run.py --sim [--lane fastsac|rpl] [--view] [--condition] [--gardian]
#                            [--pad auto|script|none] [--script "30:0.5,0,0"]
#                            [--duration 30] [--log logs/run.csv] [--record out.mp4]
#   python teleop_min/run.py --robot [--iface eth0] [--condition] [--gardian]
#                            [--pad auto|none] [--duration 60] [--log logs/run.csv]
#
# Lane rpl (mission M-RPL, 100 % additif) : scène gauntlet par défaut
#   scene/rpl_terrain_29dof_demo4.xml, policy ONNX rpl_holosoma_model_19999.onnx,
#   clamps lane RPL vx ∈ [0, 0.6] (avant uniquement), vy = 0 et wz = 0 forcés,
#   SIM UNIQUEMENT (--robot refusé avec --lane rpl).
#
# Règles de sécurité conservées du runtime d'origine :
#   - --robot est un flag EXPLICITE : aucune connexion DDS sans lui (jamais de --robot
#     implicite ; --sim ne touche à aucun réseau) ;
#   - clamps téléop SANS RECUL : vx ∈ [0, 0.5], vy ∈ [-0.4, 0.4], wz ∈ [-0.8, 0.8] ;
#   - watchdog manette 0.1 s (silence -> consignes zéro) et watchdog lowstate ;
#   - --gardian : gardien de sécurité optionnel, OFF par défaut.
import argparse
import os
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

# M-RPL : la lane rpl rend les caméras depth à chaque tick (10 Hz) -> EGL headless
# obligatoire. Posé AVANT tout import mujoco (policy_rpl importe mujoco, et le
# backend GL de mujoco se fige à l'import) : --lane rpl sans --view -> MUJOCO_GL=egl.
_argv = sys.argv[1:]
_lane_rpl = ("--lane=rpl" in _argv) or ("--lane" in _argv and _argv[_argv.index("--lane") + 1] == "rpl")
if _lane_rpl and "--view" not in _argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

from backend import G1_NUM_MOTOR  # noqa: E402
from runtime import Runtime, RuntimeConfig  # noqa: E402
from teleop import (NullTeleop, RealPadTeleop, JsRawTeleop, ScriptedTeleop,  # noqa: E402
                    detect_gamepads, pick_gamepad)
from policy_fastsac import FastsacPolicy  # noqa: E402

DEFAULT_POLICY = os.path.join(_HERE, "policies", "fastsac_g1_29dof.onnx")
# Scène par défaut : rpl_flat_43dof.xml (sol plat). La scène rpl_flat_29dof.xml est
# aussi embarquée (--scene teleop_min/scene/rpl_flat_29dof.xml) ; la référence de gate
# G1/G2 (dx = 13.40 m en 30 s à vx=0.5) est mesurée avec la scène 43dof (réf. M-H).
DEFAULT_SCENE = os.path.join(_HERE, "scene", "rpl_flat_43dof.xml")
# Lane rpl (M-RPL) : policy + scène gauntlet par défaut (référence M-D4 :
# rpl_terrain_29dof_demo4.xml, spawn (0,0,0.78), 3 runs 30 s à vx=0.6 >= 12.271 m, 0 chute)
DEFAULT_POLICY_RPL = os.path.join(_HERE, "policies", "rpl_holosoma_model_19999.onnx")
DEFAULT_SCENE_RPL = os.path.join(_HERE, "scene", "rpl_terrain_29dof_demo4.xml")
DEFAULT_LOG = os.path.join(_HERE, "logs", "run.csv")


def make_video(frames_dir: str, out_mp4: str, fps: int = 10) -> bool:
    """Assemble les frames PNG offscreen en mp4 (mode headless / Wayland)."""
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ff = "ffmpeg"
    r = subprocess.run([ff, "-y", "-framerate", str(fps), "-i",
                        os.path.join(frames_dir, "frame_%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4],
                       capture_output=True)
    return r.returncode == 0 and os.path.exists(out_mp4)


def main() -> int:
    p = argparse.ArgumentParser(description="teleop_min : pilotage G1 29dof (sim MuJoCo + réel DDS), lanes fastsac / rpl")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sim", action="store_true", help="backend MuJoCo (scène du package)")
    p.add_argument("--lane", choices=["fastsac", "rpl"], default="fastsac",
                   help="lane policy : fastsac (défaut, inchangé) ou rpl (escaliers/terrain, sim uniquement)")
    mode.add_argument("--robot", action="store_true",
                      help="backend DDS réel — flag EXPLICITE requis pour toute connexion réseau")
    p.add_argument("--iface", default="", help="interface réseau vers 192.168.123.99/24 (--robot)")
    p.add_argument("--view", action="store_true",
                   help="rendu MuJoCo à l'écran (sim uniquement, exige X11)")
    p.add_argument("--condition", action="store_true",
                   help="conditionnement manette (deadzone/expo/EMA/seuil min) entre pad et runtime")
    p.add_argument("--gardian", action="store_true",
                   help="gardien de sécurité optionnel (OFF par défaut)")
    p.add_argument("--pad", choices=["auto", "script", "none"], default="auto")
    p.add_argument("--script", default="",
                   help="pad scripté : 'duree:vx,vy,wz;...' ex '30:0.5,0,0' (phases live)")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--log", default=DEFAULT_LOG)
    p.add_argument("--scene", default=None,
                   help="scène MuJoCo (défaut selon --lane : rpl_flat_43dof.xml / rpl_terrain_29dof_demo4.xml)")
    p.add_argument("--policy", default=None,
                   help="policy ONNX (défaut selon --lane : fastsac_g1_29dof.onnx / rpl_holosoma_model_19999.onnx)")
    p.add_argument("--sim-dt", type=float, default=0.002, help="pas physique sim (500 Hz writer)")
    p.add_argument("--record", default="",
                   help="capture offscreen (frames PNG 10 fps) + mp4 — mode headless/Wayland")
    p.add_argument("--record-fps", type=int, default=10)
    args = p.parse_args()

    if args.view and not args.sim:
        p.error("--view n'est valide qu'avec --sim")
    if args.record and not args.sim:
        p.error("--record n'est valide qu'avec --sim")
    if args.lane == "rpl" and args.robot:
        p.error("--lane rpl est SIM UNIQUEMENT (jamais de --robot : verdict caméra tête fermé M1.5/M1.6)")
    if args.view:
        os.environ.pop("MUJOCO_GL", None)  # onscreen = GLFW, pas EGL headless

    # --- scène/policy par défaut selon la lane (switch à l'arrêt uniquement)
    lane = args.lane
    scene = args.scene or (DEFAULT_SCENE_RPL if lane == "rpl" else DEFAULT_SCENE)
    policy_path = args.policy or (DEFAULT_POLICY_RPL if lane == "rpl" else DEFAULT_POLICY)

    # --- policy : fastsac (gains kp/kd lus dans les métadonnées ONNX) ou rpl (M-RPL)
    if lane == "rpl":
        from policy_rpl import RplPolicy  # import local : lane rpl seule dépend de cv2
        policy = RplPolicy(policy_path)
        kps29, kds29 = policy.kps29, policy.kds29  # RPL_KP / RPL_KD de policy_rpl.py
    else:
        policy = FastsacPolicy(policy_path)
        kps29, kds29 = policy.kps29, policy.kds29

    # --- backend
    if args.robot:
        from adapter_dds import DDSBackend
        backend = DDSBackend(args.iface)
    else:
        from adapter_mujoco import MuJoCoBackend
        render_dir = ""
        if args.record:
            render_dir = args.record.rsplit(".", 1)[0] + "_frames"
            os.makedirs(render_dir, exist_ok=True)
            os.environ.setdefault("MUJOCO_GL", "egl")  # headless
        if lane == "rpl" and not args.view:
            # lane rpl : rendu depth des 2 caméras torse OBLIGATOIRE -> EGL headless
            os.environ.setdefault("MUJOCO_GL", "egl")
        backend = MuJoCoBackend(scene, sim_dt=args.sim_dt, spawner=policy.spawn_mujoco,
                                render_dir=render_dir, render_fps=args.record_fps)
        if args.view:
            backend.enable_view()
        if lane == "rpl":
            # RplLane travaille sur (m, d) du backend : bind APRES enable_view (contexte GL)
            policy.bind_mujoco(backend.m, backend.d)

    # --- téléop
    if args.pad == "none":
        teleop = NullTeleop()
    elif args.pad == "script":
        phases = []
        for item in args.script.split(";"):
            item = item.strip()
            if not item:
                continue
            d, c = item.split(":")
            phases.append((float(d), tuple(float(v) for v in c.split(",")), True))
        teleop = ScriptedTeleop(phases)
    else:
        pads = detect_gamepads()
        pad = pick_gamepad()
        print(f"[RUN] périphériques js* : {pads if pads else 'AUCUN'} -> manette retenue : "
              f"{pad if pad else 'AUCUNE'}", flush=True)
        try:
            teleop = RealPadTeleop(0) if pad else NullTeleop()
        except RuntimeError as e:
            print(f"[RUN] {e}", flush=True)
            if pad:
                try:
                    teleop = JsRawTeleop(pad["path"])  # fallback js_event (docker sans udev)
                except OSError as e2:
                    print(f"[RUN] lecture directe {pad['path']} impossible ({e2}) -> NullTeleop",
                          flush=True)
                    teleop = NullTeleop()
            else:
                teleop = NullTeleop()

    if args.condition:
        from gamepad_conditioning import ConditionedTeleop
        teleop = ConditionedTeleop(teleop)
        print("[RUN] conditionnement manette ON (deadzone 0.15 + expo 2.0 + EMA tau=0.15 s + seuil min)",
              flush=True)

    if args.gardian:
        from gardien import GardienTeleop
        state_box = [None]
        _read_state = backend.read_state

        def read_state_box():
            s = _read_state()
            state_box[0] = s
            return s

        backend.read_state = read_state_box
        teleop = GardienTeleop(teleop, state_box)
        print("[RUN] gardien de sécurité ON (off par défaut ; plafonne/annule les consignes "
              "en approche de chute)", flush=True)

    if lane == "rpl":
        # Clamps lane RPL (contrat M-RPL) : vx ∈ [0, 0.6] avant uniquement, vy = 0
        # et wz = 0 forcés (pas de recul ni de rotation) ; base_height = 0.75 =
        # default_cmd_height production de rpl_lane.py (configs/rpl_lane.yaml).
        # Slew désactivé (taux infini) : consigne directe comme le protocole M-D4
        # (rpl_segments_headless : cmd = consigne sans rampe) — la lane rpl n'ayant
        # que vx ≥ 0 (vy = wz = 0), un stop instantané reste sûr (stance).
        cfg = RuntimeConfig(log_path=args.log, vx_max=0.6,
                            vy_min=0.0, vy_max=0.0, wz_min=0.0, wz_max=0.0,
                            base_height=0.75, slew_rate=(1e9, 1e9, 1e9))
    else:
        cfg = RuntimeConfig(log_path=args.log)
    rt = Runtime(backend, policy, teleop, kps29, kds29, cfg)
    mode_name = "dds(robot)" if args.robot else "mujoco(sim)"
    print(f"[RUN] backend={mode_name} lane={lane} pad={args.pad} duration={args.duration}s "
          f"scene={os.path.basename(scene)} log={args.log}", flush=True)
    stats = rt.run(args.duration)
    dx = (stats["x_end"] - stats["x0"]) if (stats["x_end"] is not None and stats["x0"] is not None) else None
    dy = (stats["y_end"] - stats["y0"]) if (stats["y_end"] is not None and stats["y0"] is not None) else None
    print(f"[RUN] FIN fallen={stats['fallen']} z_min={stats['z_min']} "
          f"rp_max={stats['rp_max']:.3f} ticks={stats['ticks']} "
          f"dx={dx if dx is None else round(dx, 4)} dy={dy if dy is None else round(dy, 4)}",
          flush=True)
    rt.close()
    teleop.close()

    if args.record:
        frames = args.record.rsplit(".", 1)[0] + "_frames"
        ok = make_video(frames, args.record, fps=args.record_fps)
        print(f"[RUN] vidéo headless : {args.record} {'OK' if ok else 'ÉCHEC'}"
              f" (frames dans {frames}/)", flush=True)
    return 0 if not stats["fallen"] else 1


if __name__ == "__main__":
    sys.exit(main())
