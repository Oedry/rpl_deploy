#!/usr/bin/env python3
"""Mesure de l'enveloppe horizontale du G1 29 DOF (M5a — safety model).

Calcule, pour chaque posture testée, le rayon maximal (distance horizontale
au repère base/pelvis) de toutes les géométries de collision du robot,
à l'exclusion du sol et du torse central. Les postures couvrent la pose
debout (qpos0) et des variantes d'écartement des hanches et des bras.

Sortie : JSON sur stdout + intégration/results/m5a/footprint_report.json
"""
import json
import math
import sys

import numpy as np

try:
    import mujoco
except ImportError:
    print("mujoco requis", file=sys.stderr)
    sys.exit(2)

MODEL = "/rpl/deploy/deploy_mujoco/scene/rpl_terrain_29dof.xml"


def geom_radius(model, data, exclude_prefixes=("floor", "terrain", "ground")):
    """Rayon horizontal max des geoms de collision du robot autour de la base."""
    # corps racine du robot = premier corps non-monde avec masse
    base_body = None
    for i in range(model.nbody):
        if model.body_mass[i] > 1.0 and model.body_parentid[i] == 0:
            base_body = i
            break
    if base_body is None:
        raise RuntimeError("corps de base introuvable")
    base_id = base_body
    base_pos = data.xpos[base_id]
    best = 0.0
    worst_geom = None
    for g in range(model.ngeom):
        body = model.geom_bodyid[g]
        if body <= 0:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if any(p in name.lower() for p in exclude_prefixes):
            continue
        # geoms appartenant à l'environnement (parent = monde hors robot)
        in_robot = False
        b = body
        while b != 0:
            if b == base_id:
                in_robot = True
                break
            b = model.body_parentid[b]
        if not in_robot:
            continue
        gp = data.geom_xpos[g]
        r = model.geom_size[g][0] if model.geom_type[g] in (
            mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
        ) else 0.0
        d = math.hypot(gp[0] - base_pos[0], gp[1] - base_pos[1]) + r
        if d > best:
            best, worst_geom = d, name or f"geom{g}"
    return best, worst_geom


def main():
    model = mujoco.MjModel.from_xml_path(MODEL)
    data = mujoco.MjData(model)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    results = {"model": MODEL, "nkey": int(model.nkey), "postures": {}}

    # 1. pose debout par défaut
    r, g = geom_radius(model, data)
    results["postures"]["stand_qpos0"] = {"radius_m": round(r, 4), "worst_geom": g}

    # 2. variantes : écarter hanches (roll) et épaules si les joints existent
    variants = []
    for jname, delta in [
        ("left_hip_roll_joint", 0.3), ("right_hip_roll_joint", -0.3),
        ("left_shoulder_roll_joint", 0.6), ("right_shoulder_roll_joint", -0.6),
    ]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            variants.append((jid, delta))

    if variants:
        save = data.qpos.copy()
        for jid, delta in variants:
            jntadr = model.jnt_qposadr[jid]
            data.qpos[jntadr] += delta
            mujoco.mj_forward(model, data)
            r, g = geom_radius(model, data)
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            results["postures"][f"{jn}+{delta}"] = {
                "radius_m": round(r, 4), "worst_geom": g,
            }
        data.qpos[:] = save
        mujoco.mj_forward(model, data)

    # 3. rotation des jambes (balancement) : hip pitch ±
    for side in ("left", "right"):
        jname = f"{side}_hip_pitch_joint"
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            save = data.qpos.copy()
            jntadr = model.jnt_qposadr[jid]
            for delta in (-0.6, 0.6):
                data.qpos[jntadr] = save[jntadr] + delta
                mujoco.mj_forward(model, data)
                r, g = geom_radius(model, data)
                results["postures"][f"{jname}{delta:+}"] = {
                    "radius_m": round(r, 4), "worst_geom": g,
                }
            data.qpos[:] = save
            mujoco.mj_forward(model, data)

    max_r = max(p["radius_m"] for p in results["postures"].values())
    results["envelope_max_m"] = round(max_r, 4)
    results["recommended_robot_radius_m"] = round(math.ceil(max_r * 20) / 20, 2)
    results["safety_margin_m"] = 0.42
    results["recommended_clearance_m"] = round(
        results["recommended_robot_radius_m"] + 0.42, 2)

    with open("/rpl/integration/results/m5a/footprint_report.json", "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
