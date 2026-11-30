#!/usr/bin/env python3
"""Harnais headless M3 — boucle physique identique à run_sim.py sans viewer.

ATTENTION : ce harnais sert aux tests automatisés (conteneur, sans UI).
Le chemin opérateur reste run_sim.py (viewer + contrôleurs natifs). La
boucle reprend explicitement la séquence de run_sim.py : PD 500 Hz vers
la posture STAND, mj_step, bridge.tick. Le robot est ici en stance libre
(non cloué) : la gravité et les contacts agissent normalement.

Usage : python3 m3_headless_sim.py [durée_s] [--free-root]
Par défaut la racine est clouée (banc instrumenté pour valider les
conventions capteurs) ; --free-root laisse le robot tomber librement.
Sortie : stats périodiques (RTF, fréquences, mémoire), arrêt propre.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..", "..",
                                    "deploy", "deploy_mujoco")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from m3_bridge import M3RosBridge  # noqa: E402

SCENE = os.environ.get(
    "M3_SCENE",
    os.path.join(os.path.dirname(__file__), "..", "mujoco", "generated",
                 "rpl_terrain_29dof_m3.xml"),
)
STAND = np.array([
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
])
# Gains PD 29 dof G1 — identiques à configs/rpl_lane.yaml (ordre XML)
KPS = np.array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40,
                200, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
                40, 40, 40], dtype=np.float64)
KDS = np.array([2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 2.0, 2.0,
                5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)


def main() -> None:
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    rigid_root = "--free-root" not in sys.argv

    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    m.opt.timestep = 0.002
    # Posture STAND : pelvis à la hauteur nominale (0.793), joints STAND.
    d.qpos[0:3] = [0.0, 0.0, 0.793]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    # joints corps : qpos[7:] dans l'ordre XML (29 dof)
    d.qpos[7:7 + 29] = STAND
    mujoco.mj_forward(m, d)

    bridge = M3RosBridge(m, d, SCENE)

    # adresses des 29 joints corps (ordre XML, hors joint libre)
    jnt_ids = [j for j in range(m.njnt)
               if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    qpos_adr = np.array([m.jnt_qposadr[j] for j in jnt_ids])
    dof_adr = np.array([m.jnt_dofadr[j] for j in jnt_ids])
    act_of_dof = {}
    for a in range(m.nu):
        jid = int(m.actuator_trnid[a, 0])
        if jid >= 0:
            act_of_dof[int(m.jnt_dofadr[jid])] = a

    n_steps = int(duration / m.opt.timestep)
    t0 = time.time()
    for step in range(n_steps):
        tau = KPS * (STAND - d.qpos[qpos_adr]) - KDS * d.qvel[dof_adr]
        d.ctrl[:] = 0.0
        for i, dof in enumerate(dof_adr):
            a = act_of_dof.get(int(dof))
            if a is not None:
                lo, hi = m.actuator_ctrlrange[a]
                d.ctrl[a] = float(np.clip(tau[i], lo, hi))
        if rigid_root:
            # test instrumenté : racine clouée (pose instrument, pas du
            # locomotion) — pour valider les conventions sous mouvement
            d.qvel[0:6] = 0.0
            d.qpos[0:3] = [0.0, 0.0, 0.793]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_step(m, d)
        bridge.tick(m, d)
        # temps réel : même cadence que run_sim.py
        time_until = (step + 1) * m.opt.timestep - (time.time() - t0)
        if time_until > 0:
            time.sleep(time_until)
        if step % 1250 == 0 and step > 0:
            st = bridge.stats()
            print(f"[M3 sim] t={st['sim_time']:.1f}s RTF={st['rtf']:.2f} "
                  f"step={st['step_hz']:.0f}Hz pub={st['pub_hz']:.0f}Hz "
                  f"cam={st['cam_hz']:.1f}Hz depth={st['depth_ms']:.0f}ms",
                  flush=True)
    st = bridge.stats()
    print("[M3 sim] final:", st, flush=True)
    bridge.close()


if __name__ == "__main__":
    main()
