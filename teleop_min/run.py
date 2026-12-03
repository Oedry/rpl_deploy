#!/usr/bin/env python3
# PROVENANCE (mission M-PACK) : runner UNIQUE du package teleop_min (100 % nouveau),
# dérivé de rpl_deploy @ c07d5fa20b9e15a7a5c08fcc9efc299bfda71ef4
#   deploy/deploy_real/run_real.py (point d'entrée) — réduit au strict minimum :
#   lane unique fastsac, deux modes --sim / --robot.
#
# Usage :
#   python teleop_min/run.py --sim [--view] [--condition] [--gardian]
#                            [--pad auto|script|none] [--script "30:0.5,0,0"]
#                            [--duration 30] [--log logs/run.csv] [--record out.mp4]
#   python teleop_min/run.py --robot [--iface eth0] [--condition] [--gardian]
#                            [--pad auto|none] [--duration 60] [--log logs/run.csv]
#
# Règles de sécurité conservées du runtime d'origine :
#   - --robot est un flag EXPLICITE : aucune connexion DDS sans lui (jamais de --robot
#     implicite ; --sim ne touche à aucun réseau) ;
#   - clamps téléop SANS RECUL : vx ∈ [0, 0.5], vy ∈ [-0.4, 0.4], wz ∈ [-0.8, 0.8] ;
#   - watchdog manette 0.1 s (silence -> consignes zéro) et watchdog lowstate ;
#   - --gardian : gardien de sécurité optionnel, OFF par défaut.
import argparse
import os
import signal
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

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


def garde_clip_report(garde, kps29, kds29):
    """§14 étape 6 : joints dont les gains dépasseraient les plafonds du garde
    (ordre DDS 0..28 = BODY_JOINT_NAMES, vérifié dans policy_fastsac)."""
    from policy_fastsac import BODY_JOINT_NAMES
    return [(BODY_JOINT_NAMES[i], float(kps29[i]), float(kds29[i]))
            for i in range(G1_NUM_MOTOR)
            if kps29[i] > garde.kp_max[i] or kds29[i] > garde.kd_max]


def main() -> int:
    p = argparse.ArgumentParser(description="teleop_min : pilotage G1 29dof fastsac (sim MuJoCo + réel DDS)")
    mode = p.add_mutually_exclusive_group(required=False)  # --observe fonctionne sans --sim/--robot
    mode.add_argument("--sim", action="store_true", help="backend MuJoCo (scène sol plat du package)")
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
    p.add_argument("--scene", default=DEFAULT_SCENE)
    p.add_argument("--policy", default=DEFAULT_POLICY)
    p.add_argument("--sim-dt", type=float, default=0.002, help="pas physique sim (500 Hz writer)")
    p.add_argument("--record", default="",
                   help="capture offscreen (frames PNG 10 fps) + mp4 — mode headless/Wayland")
    p.add_argument("--record-fps", type=int, default=10)
    p.add_argument("--ramp-suspendu", action="store_true",
                   help="§4 révisé : applique la rampe de 3 s depuis la pose mesurée — UNIQUEMENT "
                        "si le robot est entièrement suspendu (pieds décollés). Ne jamais "
                        "utiliser avec le robot debout au sol.")
    p.add_argument("--observe", action="store_true",
                   help="C1 : lecture seule du rt/lowstate (10 s, aucun envoi, aucun garde)")
    args = p.parse_args()

    if args.observe:
        from observe import run_observe
        return run_observe(iface=args.iface, log_dir=os.path.join(_HERE, "logs"))
    if not (args.sim or args.robot):
        p.error("il faut --sim, --robot ou --observe")

    if args.view and not args.sim:
        p.error("--view n'est valide qu'avec --sim")
    if args.record and not args.sim:
        p.error("--record n'est valide qu'avec --sim")
    if args.view:
        os.environ.pop("MUJOCO_GL", None)  # onscreen = GLFW, pas EGL headless

    # --- policy fastsac (lane unique du package) : gains kp/kd lus dans les métadonnées ONNX
    policy = FastsacPolicy(args.policy)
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
        backend = MuJoCoBackend(args.scene, sim_dt=args.sim_dt, spawner=policy.spawn_mujoco,
                                render_dir=render_dir, render_fps=args.record_fps)
        if args.view:
            backend.enable_view()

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

    cfg = RuntimeConfig(log_path=args.log, ramp_suspendu=args.ramp_suspendu)  # §4 révisé
    rt = Runtime(backend, policy, teleop, kps29, kds29, cfg)
    mode_name = "dds(robot)" if args.robot else "mujoco(sim)"
    print(f"[RUN] backend={mode_name} pad={args.pad} duration={args.duration}s log={args.log}", flush=True)
    # §6 : signaux -> stop_flag. TODO phase 4 : signaux en mode DDS — le garde installera
    # ses propres handlers SIGINT/SIGTERM/SIGHUP dans demarrer() ; ne pas les écraser
    # en --robot (les nôtres ne servent qu'en sim).
    stop = {"flag": False}
    def _on_signal(signum, frame):
        stop["flag"] = True
    if not args.robot:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, _on_signal)
    rt.stop_flag = stop
    # §14 étape 6 : pré-vérification des gains vs plafonds du garde (ordre DDS 0..28)
    if args.robot:
        depasses = garde_clip_report(backend.garde, kps29, kds29)
        if depasses:
            print("[RUN] gains hors plafonds du garde (écrêtage sinon) :", flush=True)
            for name, kp, kd in depasses:
                print(f"  {name}: kp={kp:.2f} kd={kd:.2f}", flush=True)
            if os.environ.get("GARDE_ACCEPT_CLIP") != "1":
                print("[RUN] refus de démarrer (GARDE_ACCEPT_CLIP=1 pour forcer)", flush=True)
                backend.close()
                return 2
    stats = None
    try:
        stats = rt.run(args.duration)
    except KeyboardInterrupt:
        # §14 étape 5 : en --robot le garde lève KeyboardInterrupt (ses propres handlers)
        print("[RUN] KeyboardInterrupt intercepté -> arrêt propre (finally)", flush=True)
    finally:
        rt.shutdown()      # §6/§14 : amorti ~1 s en sim ; en DDS, close() -> garde.fermer()
        rt.close()
        teleop.close()
    if stats is None:
        return 0
    dx = (stats["x_end"] - stats["x0"]) if (stats["x_end"] is not None and stats["x0"] is not None) else None
    dy = (stats["y_end"] - stats["y0"]) if (stats["y_end"] is not None and stats["y0"] is not None) else None
    print(f"[RUN] FIN fallen={stats['fallen']} z_min={stats['z_min']} "
          f"rp_max={stats['rp_max']:.3f} ticks={stats['ticks']} "
          f"dx={dx if dx is None else round(dx, 4)} dy={dy if dy is None else round(dy, 4)}",
          flush=True)
    if hasattr(backend, "_overruns"):   # §10 : cadence DDS journalisée en fin de run
        print(f"[RUN] cadence DDS : dépassements={backend._overruns} "
              f"période_max={backend._period_max * 1000:.1f} ms", flush=True)

    if args.record:
        frames = args.record.rsplit(".", 1)[0] + "_frames"
        ok = make_video(frames, args.record, fps=args.record_fps)
        print(f"[RUN] vidéo headless : {args.record} {'OK' if ok else 'ÉCHEC'}"
              f" (frames dans {frames}/)", flush=True)
    if stats.get("pose_refusee"):   # §4 révisé : pose trop éloignée sans --ramp-suspendu
        return 2
    return 0 if not stats["fallen"] else 1


if __name__ == "__main__":
    sys.exit(main())
