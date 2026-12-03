#!/usr/bin/env python3
# CHANGEMENTS (M1.7) : fichier 100 % nouveau (deploy/deploy_real/run_real.py).
# Point d'entrée du runtime réel backend-agnostique.
#   - backend mujoco : PREUVE en sim (par défaut, aucune connexion réseau)
#   - backend mock   : CI rapide (robot statique debout)
#   - backend dds    : EXIGE --robot explicite (règle absolue 4) ; sans --robot -> stub
#                      qui refuse toute connexion, aucune tentative réseau.
# Exemples :
#   python run_real.py --backend mujoco --pad none --duration 60 --log logs/run.csv
#   python run_real.py --backend mock --duration 5
#   python run_real.py --backend dds --robot --iface eth0 --pad auto --duration 30
# CHANGEMENTS (M5-fastsac, 100 % ADDITIF) : nouveau choix --lane fastsac (policy_fastsac.py,
# gains kp/kd lus dans les métadonnées ONNX) + option --fastsac-policy. Les lanes homie
# (défaut) et motion sont STRICTEMENT inchangées ; aucun autre comportement modifié.
import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ORT_NUM_THREADS", "1")

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEPLOY_MUJOCO = os.path.abspath(os.path.join(_HERE, "..", "deploy_mujoco"))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_HERE, _DEPLOY_MUJOCO, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from backend import G1_NUM_MOTOR  # noqa: E402
from runtime import Runtime, RuntimeConfig  # noqa: E402
from teleop import NullTeleop, RealPadTeleop, ScriptedTeleop, detect_gamepads  # noqa: E402
from policy_homie import HomiePolicy  # noqa: E402

DEFAULT_SCENE = os.path.join(_DEPLOY_MUJOCO, "scene", "rpl_terrain_43dof.xml")  # scène M1 homie
DEFAULT_POLICY = os.path.join(_DEPLOY_MUJOCO, "policies", "homie_deploy_g1_27dof.onnx")
HOMIE_CFG = os.path.join(_DEPLOY_MUJOCO, "configs", "homie_lane_43dof.yaml")  # scales/hauteurs homie


def main() -> int:
    p = argparse.ArgumentParser(description="Runtime réel G1 29dof, backend-agnostique (M1.7)")
    p.add_argument("--backend", choices=["mujoco", "mock", "dds"], default="mujoco")
    p.add_argument("--robot", action="store_true",
                   help="flag EXPLICITE requis pour toute connexion réelle (DDS). Sans lui : aucun réseau.")
    p.add_argument("--iface", default="", help="interface réseau vers 192.168.123.99/24 (DDS, --robot)")
    p.add_argument("--pad", choices=["auto", "script", "none"], default="auto")
    p.add_argument("--script", default="",
                   help="pad scripté : 'duree:vx,vy,wz;...' ex '10:0.3,0,0;5:0,0.3,0' (toutes phases live)")
    p.add_argument("--scene", default=DEFAULT_SCENE)
    p.add_argument("--policy", default=DEFAULT_POLICY)
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--log", default=os.path.join(_HERE, "logs", "run_real.csv"))
    p.add_argument("--mock-freq", type=float, default=500.0)
    p.add_argument("--sim-dt", type=float, default=0.002, help="pas physique sim (500 Hz writer)")
    p.add_argument("--view", action="store_true",
                   help="rendu MuJoCo À L'ÉCRAN pendant la run (backend mujoco uniquement)")
    p.add_argument("--condition", choices=["off", "on"], default="off",
                   help="conditionnement manette (deadzone/expo/EMA/seuil min) entre pad et runtime")
    p.add_argument("--lane", choices=["homie", "motion", "fastsac"], default="homie",
                   help="lane policy : homie (défaut, validée M1), motion (motion.pt, option A/B) "
                        "ou fastsac (candidat A/B M5, policies/fastsac_g1_29dof.onnx)")
    p.add_argument("--motion-policy", default=os.path.join(_REPO_ROOT, "deploy", "pre_train", "g1", "motion.pt"))
    p.add_argument("--fastsac-policy", default=os.path.join(_DEPLOY_MUJOCO, "policies", "fastsac_g1_29dof.onnx"))
    p.add_argument("--render-dir", default="", help="capture offscreen des frames PNG (ex. test A/B)")
    p.add_argument("--render-fps", type=int, default=10)
    args = p.parse_args()

    if args.view:
        # onscreen = GLFW, pas EGL headless
        os.environ.pop("MUJOCO_GL", None)

    # --- sécurité réseau (règle absolue 4) : dds sans --robot -> stub, jamais de connexion
    if args.backend == "dds" and not args.robot:
        from adapter_dds import DDSStubBackend
        backend = DDSStubBackend()
        print("[RUN] backend=dds SANS --robot -> stub sécurisé (aucune tentative réseau). "
              "Relancer avec --robot pour le déploiement réel.", flush=True)
    elif args.backend == "dds":
        from adapter_dds import DDSBackend
        backend = DDSBackend(args.iface)
    elif args.backend == "mock":
        from adapter_mock import MockBackend
        backend = MockBackend(freq=args.mock_freq)
    else:
        from adapter_mujoco import MuJoCoBackend
        if args.lane == "motion":
            from policy_motion import MotionPolicy, KDS29, KPS29
            policy = MotionPolicy(args.motion_policy)
            kps29, kds29 = KPS29, KDS29
        elif args.lane == "fastsac":
            from policy_fastsac import FastsacPolicy
            policy = FastsacPolicy(args.fastsac_policy)
            kps29, kds29 = policy.kps29, policy.kds29  # métadonnées ONNX
        else:
            policy = HomiePolicy(args.policy, _homie_cfg())
            from homie_lane import HOMIE_KD29, HOMIE_KP29  # gains 29 DDL, configs du repo
            kps29, kds29 = HOMIE_KP29, HOMIE_KD29
        backend = MuJoCoBackend(args.scene, sim_dt=args.sim_dt, spawner=policy.spawn_mujoco,
                                render_dir=args.render_dir, render_fps=args.render_fps)
        if args.view:
            backend.enable_view()

    # --- policy pour mock
    if args.backend == "mock":
        if args.lane == "motion":
            from policy_motion import MotionPolicy, KDS29, KPS29
            policy = MotionPolicy(args.motion_policy)
            kps29, kds29 = KPS29, KDS29
        elif args.lane == "fastsac":
            from policy_fastsac import FastsacPolicy
            policy = FastsacPolicy(args.fastsac_policy)
            kps29, kds29 = policy.kps29, policy.kds29
        else:
            policy = HomiePolicy(args.policy, _homie_cfg())
            from homie_lane import HOMIE_KD29, HOMIE_KP29
            kps29, kds29 = HOMIE_KP29, HOMIE_KD29
    if args.backend == "dds":
        policy = None
        kps29 = kds29 = np.zeros(G1_NUM_MOTOR)  # non utilisés (le stub refuse tout)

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
    else:  # auto : manette réelle détectée (souris/clavier refusés), sinon none
        pads = detect_gamepads()
        from teleop import pick_gamepad
        pad = pick_gamepad()
        print(f"[RUN] périphériques js* : {pads if pads else 'AUCUN'} -> manette retenue : "
              f"{pad if pad else 'AUCUNE'}", flush=True)
        try:
            teleop = RealPadTeleop(0) if pad else NullTeleop()
        except RuntimeError as e:
            print(f"[RUN] {e} -> NullTeleop", flush=True)
            teleop = NullTeleop()

    if args.condition == "on":
        from gamepad_conditioning import ConditionedTeleop
        teleop = ConditionedTeleop(teleop)
        print("[RUN] conditionnement manette ON (deadzone 0.15 + expo 2.0 + EMA tau=0.15 s + seuil min)",
              flush=True)

    cfg = RuntimeConfig(log_path=args.log)
    rt = Runtime(backend, policy, teleop, kps29, kds29, cfg)
    print(f"[RUN] backend={backend.name} pad={args.pad} duration={args.duration}s log={args.log}", flush=True)
    stats = rt.run(args.duration)
    print(f"[RUN] FIN fallen={stats['fallen']} z_min={stats['z_min']} "
          f"rp_max={stats['rp_max']:.3f} ticks={stats['ticks']}", flush=True)
    rt.close()
    teleop.close()
    return 0 if not stats["fallen"] else 1


def _homie_cfg() -> dict:
    with open(HOMIE_CFG) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


if __name__ == "__main__":
    sys.exit(main())
