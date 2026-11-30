#!/usr/bin/env python3
"""m5a_characterization.py — batterie de caractérisation locomotion M5a.

Mesure, sur la boucle physique RPL réelle (mapping M4.0 validé), commandes
demandées vs mouvements réellement observés :

  E0  stabilisation stance initiale
  E1  marche avant 0.15 / 0.3 / 0.5 m/s (0.5 = clamp PROVISOIRE M4 à valider)
  E2  arrêt consigne nulle (latch WALK historique) : dérive + temps
  E3  marche arrière -0.15 m/s
  E4  rotation +0.4 / -0.4 rad/s (sur place via latch)
  E5  virage combiné (0.2, +0.4)
  E6  arrêt watchdog -> STANCE forcée : dérive, temps de stabilisation
  E7  endurance : marche 0.2 m/s prolongée (rep 5 uniquement)

5 répétitions (reps 1-5, seeds 1-5 ; rep 5 = endurance). CSV brut + JSON
métriques par réplication dans integration/results/m5a/.

Usage : python3 m5a_characterization.py [out_dir] [reps]
Critères (fixés AVANT mesure, dans docs/M5A_LOCOMOTION_CHARACTERIZATION.md) :
  - aucune chute (z > 0.5 m) sur toutes les réplications ;
  - vitesse/régime transitoire MESURÉS (rapport réel/commandé rapporté tel quel,
    aucune limite physique déclarée sans mesure) ;
  - arrêt watchdog : stand_command -> 0 et |v| < 0.05 m/s dans la fenêtre ;
  - reproductibilité : écart-type inter-réplications rapporté.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

COLS = ["t_sim", "pelvis_z", "x", "y", "roll", "pitch", "yaw", "wx", "wy", "wz",
        "stand_cmd", "tgt_vx", "tgt_vy", "tgt_wz", "cmd_vx", "cmd_vy", "cmd_wz",
        "act_l2", "jtgt_dev_l2", "ncon_L", "fz_L", "ncon_R", "fz_R", "airborne",
        "auto_mode", "watchdog", "cmd_age_s"]
IDX = {c: i for i, c in enumerate(COLS)}

CONTROL_DT = 0.02  # 50 Hz


def schedule(long_endurance: bool) -> list[dict]:
    seg: list[dict] = []
    t = 3.0

    def add(dur, vx=0.0, wz=0.0, kind="walk"):
        nonlocal t
        seg.append({"t": round(t, 3), "dur": dur, "vx": vx, "wz": wz, "kind": kind})
        t += dur

    add(5.0, 0.15)            # E1a
    add(4.0, 0.0, 0.0)        # E2a arrêt latch
    add(5.0, 0.3)             # E1b
    add(4.0, 0.0, 0.0)        # E2b
    add(5.0, 0.5)             # E1c (clamp provisoire)
    add(4.0, 0.0, 0.0)        # E2c
    add(5.0, -0.15)           # E3 arrière
    add(4.0, 0.0, 0.0)        # E2d
    add(4.0, 0.0, 0.4)        # E4a rot +
    add(4.0, 0.0, -0.4)       # E4b rot -
    add(6.0, 0.2, 0.4)        # E5 virage
    add(3.0, 0.0, 0.0)        # stabilisation latch
    add(5.0, kind="watchdog")  # E6 watchdog -> stance forcée
    add(4.0, 0.2)             # reprise après stance
    add(4.0, kind="watchdog")  # re-stop
    if long_endurance:
        add(60.0, 0.2)        # E7 endurance
        add(4.0, 0.0, 0.0)
    return seg


def window(rows: list[list], t0: float, t1: float) -> list[list]:
    return [r for r in rows if t0 <= r[IDX["t_sim"]] < t1]


def deriv_v(rows_w: list[list], key_x: str, key_t: str = "t_sim") -> float:
    """Vitesse moyenne par régression sur la fenêtre (positions absolues)."""
    if len(rows_w) < 5:
        return float("nan")
    xs = [r[IDX[key_x]] for r in rows_w]
    ts = [r[IDX[key_t]] for r in rows_w]
    n = len(xs)
    mx, mt = sum(xs) / n, sum(ts) / n
    num = sum((xs[i] - mx) * (ts[i] - mt) for i in range(n))
    den = sum((ts[i] - mt) ** 2 for i in range(n))
    return num / den if den > 0 else float("nan")


def yaw_rate(rows_w: list[list]) -> float:
    # yaw est cyclique : intégrer les deltas déroulés (wrap ±π correct)
    import math
    if len(rows_w) < 5:
        return float("nan")
    total = 0.0
    prev = None
    for r in rows_w:
        y = r[IDX["yaw"]]
        if prev is not None:
            d = (y - prev + math.pi) % (2 * math.pi) - math.pi
            total += d
        prev = y
    span = rows_w[-1][IDX["t_sim"]] - rows_w[0][IDX["t_sim"]]
    return total / span if span > 0 else float("nan")


def body_velocity(rows_w: list[list]) -> tuple[float, float]:
    """Vitesse moyenne en repère CORPS (v le long du heading, v latéral).

    La translation map-frame est projetée sur le heading moyen de la fenêtre :
    indispensable après une rotation (le x map n'est plus l'avant du robot)."""
    import math
    if len(rows_w) < 5:
        return float("nan"), float("nan")
    yaws = [r[IDX["yaw"]] for r in rows_w]
    # heading moyen : moyenne des vecteurs unitaires (robuste au wrap)
    cy = statistics.fmean(math.cos(y) for y in yaws)
    sy = statistics.fmean(math.sin(y) for y in yaws)
    heading = math.atan2(sy, cy)
    vxs = deriv_v(rows_w, "x")
    vys = deriv_v(rows_w, "y")
    if vxs != vxs:
        return float("nan"), float("nan")
    vb = vxs * math.cos(heading) + vys * math.sin(heading)
    vl = -vxs * math.sin(heading) + vys * math.cos(heading)
    return vb, vl


def speed_mag(rows_w: list[list]) -> float:
    if len(rows_w) < 5:
        return float("nan")
    vxs = deriv_v(rows_w, "x")
    vys = deriv_v(rows_w, "y")
    return (vxs ** 2 + vys ** 2) ** 0.5


def exp_metrics(rows: list[list], name: str, t0: float, t1: float,
                cmd_vx: float, cmd_wz: float) -> dict:
    w = window(rows, t0 + 1.0, t1 - 0.2)  # régime établi
    out = {"exp": name, "t0": t0, "t1": t1, "cmd_vx": cmd_vx, "cmd_wz": cmd_wz,
           "n_rows": len(w)}
    if cmd_vx:
        vb, vl = body_velocity(w)
        out["vx_body"] = round(vb, 4)
        out["vy_body"] = round(vl, 4)
        out["ratio_vx"] = round(vb / cmd_vx, 3)
    if cmd_wz:
        out["yaw_rate_actual"] = round(yaw_rate(w), 4)
        out["ratio_wz"] = round(out["yaw_rate_actual"] / cmd_wz, 3) if cmd_wz else None
    wfull = window(rows, t0, t1)
    out["z_min"] = round(min((r[IDX["pelvis_z"]] for r in wfull), default=0.0), 3)
    out["roll_absmax"] = round(max((abs(r[IDX["roll"]]) for r in wfull), default=0.0), 3)
    out["pitch_absmax"] = round(max((abs(r[IDX["pitch"]]) for r in wfull), default=0.0), 3)
    # appuis
    out["airborne_frac"] = round(sum(r[IDX["airborne"]] for r in wfull) / max(len(wfull), 1), 3)
    out["single_support_frac"] = round(
        sum(1 for r in wfull if (r[IDX["ncon_L"]] > 0) != (r[IDX["ncon_R"]] > 0))
        / max(len(wfull), 1), 3)
    return out


def stop_metrics(rows: list[list], name: str, t0: float, t1: float) -> dict:
    """Arrêt : dérive depuis la consigne nulle + temps de stabilisation."""
    w = window(rows, t0, t1)
    out = {"exp": name, "t0": t0, "t1": t1, "n_rows": len(w)}
    if not w:
        return out
    x0, y0 = w[0][IDX["x"]], w[0][IDX["y"]]
    out["drift_m"] = 0.0
    settle_t = None
    for r in w:
        d = ((r[IDX["x"]] - x0) ** 2 + (r[IDX["y"]] - y0) ** 2) ** 0.5
        out["drift_m"] = max(out["drift_m"], round(d, 4))
    # vitesse par fenêtres glissantes de 0.5 s
    for r in w:
        wg = window(w, r[IDX["t_sim"]], r[IDX["t_sim"]] + 0.5)
        if len(wg) >= 10 and speed_mag(wg) < 0.05:
            settle_t = r[IDX["t_sim"]] - t0
            break
    out["settle_s"] = round(settle_t, 2) if settle_t is not None else None
    out["stand_cmd_end"] = w[-1][IDX["stand_cmd"]]
    out["z_min"] = round(min((r[IDX["pelvis_z"]] for r in w), default=0.0), 3)
    return out


def ramp_metrics(rows: list[list], name: str, t0: float, target_vx: float) -> dict:
    """Temps de mise en mouvement : première fenêtre 0.5 s >= 90 % du régime établi."""
    steady, _ = body_velocity(window(rows, t0 + 3.0, t0 + 5.0))
    out = {"exp": name, "target_vx": target_vx, "steady_vx": round(steady, 4)}
    if not target_vx or abs(steady) < 0.01:
        out["ramp_s"] = None
        return out
    t = t0
    while t < t0 + 5.0:
        v, _ = body_velocity(window(rows, t, t + 0.5))
        if abs(v) >= 0.9 * abs(steady):
            out["ramp_s"] = round(t - t0, 2)
            return out
        t += 0.1
    out["ramp_s"] = None
    return out


def load_rows(csv_path: str) -> list[list]:
    with open(csv_path) as f:
        rows = [r for r in csv.reader(f)][1:]
    rows = [[float(x) if i < len(COLS) - 3 else x for i, x in enumerate(r)]
            for r in rows if r]
    for r in rows:
        r[IDX["auto_mode"]] = str(r[IDX["auto_mode"]])
        r[IDX["watchdog"]] = str(r[IDX["watchdog"]])
        r[IDX["cmd_age_s"]] = float(r[IDX["cmd_age_s"]])
    return rows


def analyze_rep(rep: int, out_dir: str, rows: list[list], sched: list[dict],
                endurance: bool = False, summary: dict | None = None,
                wall: float = 0.0) -> dict:
    exps: list[dict] = []
    t = 3.0
    labels = [("E1a fwd0.15", 0.15, 0.0, "exp"), ("E2a stop-latch", 0, 0, "stop"),
              ("E1b fwd0.3", 0.3, 0.0, "exp"), ("E2b stop-latch", 0, 0, "stop"),
              ("E1c fwd0.5", 0.5, 0.0, "exp"), ("E2c stop-latch", 0, 0, "stop"),
              ("E3 back0.15", -0.15, 0.0, "exp"), ("E2d stop-latch", 0, 0, "stop"),
              ("E4a rot+0.4", 0.0, 0.4, "exp"), ("E4b rot-0.4", 0.0, -0.4, "exp"),
              ("E5 arc", 0.2, 0.4, "exp"), ("E2e stop-latch", 0, 0, "stop"),
              ("E6 watchdog-stand", 0, 0, "stop"),
              ("E6b resume", 0.2, 0.0, "exp"), ("E6c watchdog-stand2", 0, 0, "stop")]
    if endurance:
        labels.append(("E7 endurance0.2", 0.2, 0.0, "exp"))
        labels.append(("E7 stop-latch", 0, 0, "stop"))
    watchdog_segs = [s for s in sched if s.get("kind") == "watchdog"]
    for (name, cvx, cwz, kind) in labels:
        dur_seg = next(s["dur"] for s in sched
                       if abs(s["t"] - t) < 1e-6)
        if kind == "exp":
            m = exp_metrics(rows, name, t, t + dur_seg, cvx, cwz)
            if abs(cvx) > 0 and abs(cvx) < 0.45 and name.startswith("E1"):
                m.update(ramp_metrics(rows, name, t, cvx))
        else:
            m = stop_metrics(rows, name, t, t + dur_seg)
        exps.append(m)
        t += dur_seg

    # transition STANCE forcée : stand_cmd doit passer à 0 pendant E6/E6c
    for nm, seg in (("E6 watchdog-stand", watchdog_segs[0]),
                    ("E6c watchdog-stand2", watchdog_segs[1])):
        w = window(rows, seg["t"], seg["t"] + seg["dur"])
        stands = sorted({r[IDX["stand_cmd"]] for r in w})
        for e in exps:
            if e["exp"] == nm:
                e["stand_values"] = stands
                e["stand_forced_ok"] = 0.0 in stands

    result = {"rep": rep, "seed": rep, "endurance": endurance,
              "t_fall_s": (summary or {}).get("t_fall_s", "n/a(reanalyze)"),
              "z_min": round(min((r[IDX["pelvis_z"]] for r in rows), default=0.0), 3),
              "rtf": (summary or {}).get("rtf"), "wall_s": round(wall, 1), "exps": exps}
    with open(os.path.join(out_dir, f"char_rep{rep}_metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def aggregate(results: list[dict], out_dir: str) -> dict:
    """Agrégat inter-réplications : moyenne ± écart-type des métriques clés."""
    keys = ["ratio_vx", "ratio_wz", "drift_m", "settle_s", "ramp_s"]
    agg: dict = {"n_reps": len(results),
                 "any_fall": any((r.get("t_fall_s") not in (None, "none", "n/a(reanalyze)"))
                                 or (r["z_min"] < 0.5) for r in results),
                 "z_min_all": min(r["z_min"] for r in results)}
    per_exp: dict[str, dict[str, list]] = {}
    for r in results:
        for e in r["exps"]:
            d = per_exp.setdefault(e["exp"], {})
            for k in keys:
                v = e.get(k)
                if v is not None and v == v:  # pas NaN
                    d.setdefault(k, []).append(v)
            if "stand_forced_ok" in e:
                d.setdefault("stand_forced_ok", []).append(e["stand_forced_ok"])
    summary = {}
    for name, d in per_exp.items():
        summary[name] = {
            k: {"mean": round(statistics.mean(v), 4),
                "std": round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
                "min": round(min(v), 4), "max": round(max(v), 4)}
            for k, v in d.items() if k != "stand_forced_ok"}
        if "stand_forced_ok" in d:
            summary[name]["stand_forced_ok"] = f"{sum(d['stand_forced_ok'])}/{len(d['stand_forced_ok'])}"
    agg["per_experiment"] = summary
    with open(os.path.join(out_dir, "characterization_summary.json"), "w") as f:
        json.dump(agg, f, indent=2)
    return agg


def run_rep(rep: int, out_dir: str, endurance: bool) -> dict:
    import m4_stab_sim  # requiert mujoco : uniquement en mode simulation
    sched = schedule(endurance)
    sp = os.path.join(out_dir, f"schedule_rep{rep}.json")
    with open(sp, "w") as f:
        json.dump(sched, f, indent=2)
    dur = sched[-1]["t"] + sched[-1]["dur"] + 2.0
    csv_path = os.path.join(out_dir, f"char_rep{rep}.csv")
    os.environ["M4_SCHEDULE"] = sp
    os.environ["M4_SEED"] = str(rep)
    t0 = time.time()
    summary = m4_stab_sim.run_sim(dur, csv_path, realtime=False)
    wall = time.time() - t0
    rows = load_rows(csv_path)
    return analyze_rep(rep, out_dir, rows, sched, endurance=endurance,
                       summary=summary, wall=wall)


def reanalyze(out_dir: str, n_reps: int) -> list[dict]:
    """Recalcule les métriques depuis les CSV existants (sans re-simulation)."""
    results = []
    for rep in range(1, n_reps + 1):
        csv_path = os.path.join(out_dir, f"char_rep{rep}.csv")
        sched_path = os.path.join(out_dir, f"schedule_rep{rep}.json")
        rows = load_rows(csv_path)
        with open(sched_path) as f:
            sched = json.load(f)
        endurance = any(s.get("kind") == "walk" and s.get("dur", 0) >= 60.0 for s in sched)
        results.append(analyze_rep(rep, out_dir, rows, sched, endurance=endurance))
    return results


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else os.path.join(
        HERE, "..", "results", "m5a")
    n_reps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    os.makedirs(out_dir, exist_ok=True)
    if "--reanalyze" in sys.argv:
        results = reanalyze(out_dir, n_reps)
    else:
        results = []
        for rep in range(1, n_reps + 1):
            print(f"\n=== M5a caractérisation — réplication {rep}/{n_reps} ===", flush=True)
            results.append(run_rep(rep, out_dir, endurance=(rep == n_reps)))
    agg = aggregate(results, out_dir)
    ok = not agg["any_fall"]
    print("\n[M5a SUMMARY] any_fall=%s z_min_all=%.3f reps=%d"
          % (agg["any_fall"], agg["z_min_all"], agg["n_reps"]), flush=True)
    for name, s in agg["per_experiment"].items():
        line = f"  {name}: "
        if "ratio_vx" in s:
            line += f"ratio_vx={s['ratio_vx']['mean']}±{s['ratio_vx']['std']} "
        if "ratio_wz" in s:
            line += f"ratio_wz={s['ratio_wz']['mean']}±{s['ratio_wz']['std']} "
        if "drift_m" in s:
            line += f"drift={s['drift_m']['mean']}m "
        if "settle_s" in s:
            line += f"settle={s['settle_s']['mean']}s "
        if "ramp_s" in s:
            line += f"ramp={s['ramp_s']['mean']}s "
        if "stand_forced_ok" in s:
            line += f"stand_forced={s['stand_forced_ok']}"
        print(line, flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
