"""TESTS UNIQUEMENT, jamais avec --robot — jamais importé par run.py ni par le runtime.

Sim MuJoCo pilotée manette, avec le garde ÉMULÉ en direct : chaque commande du backend
sim passe par tests/garde_emulation.py (filtrage kp/kd/tau/q + limite de vitesse de
consigne) et les critères d'arrêt émulés (inclinaison, gyro, dq mesuré, écart).
Affiche 1 ligne/s ; à la fin imprime et sauvegarde le bilan dans logs/.
Usage (depuis la racine du worktree) :
  ~/rpl_deploy/venv/bin/python teleop_min/dev/sim_garde_live.py --pad auto --view --duration 60 --vmax 10.0
  ~/rpl_deploy/venv/bin/python teleop_min/dev/sim_garde_live.py --pad script --script "30:0.3,0,0" --duration 30
"""
import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))        # teleop_min/
sys.path.insert(0, os.path.join(_HERE, "..", "tests"))  # garde_emulation

import numpy as np  # noqa: E402

from adapter_mujoco import MuJoCoBackend  # noqa: E402
from policy_fastsac import FastsacPolicy  # noqa: E402
from runtime import Runtime, RuntimeConfig  # noqa: E402
from teleop import NullTeleop, RealPadTeleop, ScriptedTeleop, detect_gamepads, pick_gamepad  # noqa: E402
from garde_emulation import GardeEmulation  # noqa: E402

DEFAULT_SCENE = os.path.join(_HERE, "..", "scene", "rpl_flat_43dof.xml")
DEFAULT_POLICY = os.path.join(_HERE, "..", "policies", "fastsac_g1_29dof.onnx")


def run(vmax, pad, script, duration, view, log_dir):
    os.environ.setdefault("MUJOCO_GL", "egl")
    policy = FastsacPolicy(DEFAULT_POLICY)
    be = MuJoCoBackend(DEFAULT_SCENE, sim_dt=0.002, spawner=policy.spawn_mujoco)
    emu = GardeEmulation(be, vitesse_cible_max=vmax)
    if pad == "script":
        phases = []
        for item in script.split(";"):
            d, c = item.split(":")
            phases.append((float(d), tuple(float(v) for v in c.split(",")), True))
        teleop = ScriptedTeleop(phases)
    elif pad == "none":
        teleop = NullTeleop()
    else:
        pads = detect_gamepads()
        print(f"[LIVE] js* : {pads}", flush=True)
        teleop = RealPadTeleop(0) if pick_gamepad() else NullTeleop()
    if view:
        be.enable_view()

    rt = Runtime(emu, policy, teleop, policy.kps29, policy.kds29,
                 RuntimeConfig(log_path=""))
    emu.on_stop = lambda raison: (print(f"[LIVE] ARRÊT garde émulé : {raison}", flush=True),
                                  rt.stop_flag.__setitem__("flag", True))

    # affichage 1 ligne/s via le compteur de ticks de l'émulation
    orig_adv = emu.advance
    state = {"t0": time.monotonic(), "n": 0}
    def adv(dt):
        out = orig_adv(dt)
        state["n"] += 1
        if state["n"] % 500 == 0:
            t = state["n"] * 0.002
            print(f"[LIVE] t={t:.1f}s cmd=({rt.cmd[0]:+.2f},{rt.cmd[1]:+.2f},{rt.cmd[2]:+.2f}) "
                  f"bridés={100*emu.n_vitesse/max(1,state['n']):.1f}% kd_clip={emu.n_kd} "
                  f"arrets={sorted(emu.stops) or 'aucun'}", flush=True)
        return out
    emu.advance = adv

    stats = rt.run(duration)
    bilan = {
        "duree_s": stats["sim_time_s"], "fallen": stats["fallen"],
        "z_min": stats["z_min"], "rp_max": stats["rp_max"],
        "dx": (stats["x_end"] - stats["x0"]) if stats["x_end"] is not None else None,
        "vmax": vmax, "ticks": stats["ticks"],
        "bridges_pct": 100 * emu.n_vitesse / max(1, stats["ticks"]),
        "kp_clip": emu.n_kp, "kd_clip": emu.n_kd, "q_lim": emu.n_q_lim,
        "incl_max": emu.incl_max, "gyro_max": emu.gyro_max_obs,
        "dq_mes_max": emu.dq_mes_max, "ecart_max": emu.ecart_max,
        "arrets_garde_emule": sorted(emu.stops),
        "events": stats["events"],
    }
    print("[LIVE] BILAN " + json.dumps({k: v for k, v in bilan.items() if k != "events"},
                                       default=str), flush=True)
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"sim_garde_live_{int(time.time())}.json")
    with open(path, "w") as f:
        json.dump(bilan, f, indent=2, default=str)
    print(f"[LIVE] bilan sauvegardé : {path}", flush=True)
    rt.close()
    teleop.close()
    return bilan


def main() -> int:
    p = argparse.ArgumentParser(description="sim manette + garde émulé (TESTS UNIQUEMENT)")
    p.add_argument("--vmax", choices=["3.0", "10.0", "none"], default="10.0")
    p.add_argument("--pad", choices=["auto", "script", "none"], default="auto")
    p.add_argument("--script", default="")
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--view", action="store_true")
    p.add_argument("--log-dir", default=os.path.join(_HERE, "..", "logs"))
    args = p.parse_args()
    vmax = None if args.vmax == "none" else float(args.vmax)
    bilan = run(vmax, args.pad, args.script, args.duration, args.view, args.log_dir)
    return 0 if not bilan["fallen"] else 1


if __name__ == "__main__":
    sys.exit(main())
