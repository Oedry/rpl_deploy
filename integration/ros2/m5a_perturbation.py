#!/usr/bin/env python3
"""m5a_perturbation.py — tests d'appuis et de perturbations M5a (§3.2).

Le modèle 29 DOF actif n'a AUCUN capteur <force> (vérifié : seuls jointpos/
jointvel/jointactuatorfrc + site IMU). L'état d'appui est donc dérivé
UNIQUEMENT de mjData.contact + mj_contactForce (harnais), croisé avec la
cinématique (airborne). Ces tests caractérisent la robustesse de cet état :
double appui, appui simple (marche), pied levé (airborne), balancement
(roll/pitch), poussées latérale/avant, contact obstacle (boîte statique).

Cas (5 répétitions chacun) :
  P1 stance + poussée latérale 60 N / 0.5 s
  P2 stance + poussée avant 60 N / 0.5 s
  P3 marche 0.2 + poussée latérale 40 N / 0.3 s
  P4 marche 0.2 vers boîte obstacle (contact volontaire latéral au passage)
  P5 poussée latérale forte 100 N / 0.5 s pendant stance (limite)

Critères : pas de chute (z>0.5), reprise d'équilibre (|v|<0.05 en 3 s après
la fin de la poussée pour P1-P3/P5), contact obstacle détecté (ncon>0).

Usage : python3 m5a_perturbation.py [out_dir]
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from m5a_characterization import COLS, IDX, load_rows  # noqa: E402


def window(rows, t0, t1):
    return [r for r in rows if t0 <= r[IDX["t_sim"]] < t1]


def run_case(name: str, out_dir: str, rep: int, sched: list[dict],
             push: str | None = None, obstacle: str | None = None) -> dict:
    import m4_stab_sim
    sp = os.path.join(out_dir, f"pert_sched_{name}_rep{rep}.json")
    with open(sp, "w") as f:
        json.dump(sched, f, indent=2)
    dur = sched[-1]["t"] + sched[-1]["dur"] + 2.0
    csv_path = os.path.join(out_dir, f"pert_{name}_rep{rep}.csv")
    os.environ["M4_SCHEDULE"] = sp
    os.environ["M4_SEED"] = str(rep)
    os.environ.pop("M4_PUSH", None)
    os.environ.pop("M4_OBSTACLE_BOX", None)
    if push:
        os.environ["M4_PUSH"] = push
    if obstacle:
        os.environ["M4_OBSTACLE_BOX"] = obstacle
    summary = m4_stab_sim.run_sim(dur, csv_path, realtime=False)
    rows = load_rows(csv_path)
    # analyse : avant / pendant / après perturbation
    res: dict = {"case": name, "rep": rep, "z_min": summary["z_min"],
                 "t_fall": summary["t_fall_s"]}
    return res, rows, summary


def analyze_window(rows, t0, t1, label):
    w = window(rows, t0, t1)
    if not w:
        return {label: None}
    return {
        f"{label}_z_min": round(min(r[IDX["pelvis_z"]] for r in w), 3),
        f"{label}_roll_absmax": round(max(abs(r[IDX["roll"]]) for r in w), 3),
        f"{label}_ncon_L_max": int(max(r[IDX["ncon_L"]] for r in w)),
        f"{label}_ncon_R_max": int(max(r[IDX["ncon_R"]] for r in w)),
        f"{label}_fz_max": round(max(max(r[IDX["fz_L"]], r[IDX["fz_R"]]) for r in w), 1),
        f"{label}_airborne_frac": round(sum(r[IDX["airborne"]] for r in w) / len(w), 3),
    }


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "m5a")
    os.makedirs(out_dir, exist_ok=True)
    n_reps = 5
    results = []
    for rep in range(1, n_reps + 1):
        # P1/P2/P5 : stance + poussée ; P3 : marche + poussée ; P4 : contact obstacle
        for name, sched, push, obstacle in [
            ("P1_stance_push_lat",
             [{"t": 2.0, "dur": 8.0, "vx": 0.0, "wz": 0.0, "kind": "walk"}],
             "4.0:0.5:0:60:0", None),   # +y latéral
            ("P2_stance_push_fwd",
             [{"t": 2.0, "dur": 8.0, "vx": 0.0, "wz": 0.0, "kind": "walk"}],
             "4.0:0.5:60:0:0", None),
            ("P3_walk_push_lat",
             [{"t": 2.0, "dur": 10.0, "vx": 0.2, "wz": 0.0, "kind": "walk"}],
             "5.0:0.3:0:40:0", None),
            ("P4_walk_obstacle",
             [{"t": 2.0, "dur": 12.0, "vx": 0.2, "wz": 0.0, "kind": "walk"}],
             None, "1.6,0,0.25,0.1,0.6,0.25"),
            ("P5_stance_push_strong",
             [{"t": 2.0, "dur": 8.0, "vx": 0.0, "wz": 0.0, "kind": "walk"}],
             "4.0:0.5:0:100:0", None),
        ]:
            res, rows, summary = run_case(name, out_dir, rep, sched, push, obstacle)
            res.update(analyze_window(rows, 2.0, 4.0, "pre"))
            if push:
                t, dur_p, _, _, _ = (float(v) for v in push.split(":"))
                res.update(analyze_window(rows, t, t + dur_p, "push"))
                res.update(analyze_window(rows, t + dur_p, t + dur_p + 3.0, "post"))
                # reprise d'équilibre : |v| < 0.05 sur 0.5 s dans post
                from m5a_characterization import deriv_v
                settled = None
                tcur = t + dur_p
                while tcur < t + dur_p + 3.0:
                    w = window(rows, tcur, tcur + 0.5)
                    if len(w) >= 10:
                        v = (deriv_v(w, "x") ** 2 + deriv_v(w, "y") ** 2) ** 0.5
                        if v < 0.05:
                            settled = round(tcur - (t + dur_p), 2)
                            break
                    tcur += 0.1
                res["recover_s"] = settled
            if obstacle:
                res.update(analyze_window(rows, 2.0, 12.0, "run"))
            results.append(res)
            print(f"[{name} rep{rep}] z_min={res['z_min']} t_fall={res['t_fall']}"
                  + (f" recover={res.get('recover_s')}s" if push else ""), flush=True)

    with open(os.path.join(out_dir, "perturbation_summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    n_ok = sum(1 for r in results if r["t_fall"] == "none" and r["z_min"] > 0.5)
    print(f"\n[M5a PERTURBATION] {n_ok}/{len(results)} sans chute", flush=True)
    return 0 if n_ok == len(results) else 2


if __name__ == "__main__":
    sys.exit(main())
