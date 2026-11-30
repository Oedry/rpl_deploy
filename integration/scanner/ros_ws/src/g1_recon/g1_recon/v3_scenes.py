"""V3 scenes: object on pedestal, obstacles, clutter — composed at runtime.

Same contract as zone_scene.py: the walker scene (g1_pipeline_test.xml) is
NEVER modified; a copy with the calibration box replaced is written under
data/v3_scenes/<name>/ together with a ground_truth.yaml used ONLY for
evaluation and obstacle description.

Ground truth objects carry a "role":
  target   - object to reconstruct (scan center; follows the object-orbit
             keep-out convention, like the calibration box today)
  support  - pedestal/table UNDER the target; excluded from the scan mesh
             by the selection cylinder, still avoided by navigation like
             any other object (zone convention: 0.42 m + robot radius from
             its center)
  obstacle - free-standing occluder / collision hazard

The scan center and bounding radius for trials are in the "target" block.
"""

from __future__ import annotations

from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

BASE_SCENE = Path(f"{G1_SCANNER_ROOT}/ros_ws/src/g1_recon/models/g1_pipeline_test.xml")
V3_OUT_DIR = Path(f"{G1_SCANNER_ROOT}/data/v3_scenes")

# role -> rgba (target stays the calibration red so operator clicks and
# mesh color checks keep working)
ROLE_RGBA = {
    "target": "0.8 0.1 0.1 1",
    "support": "0.45 0.45 0.48 1",
    "obstacle": "0.30 0.55 0.80 1",
}


def _box(name, role, half, pos, rgba):
    return (f'    <geom name="{name}" type="box" '
            f'size="{half[0]} {half[1]} {half[2]}" '
            f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
            f'rgba="{rgba}" />')


def _cyl(name, role, radius, half_height, pos, rgba):
    return (f'    <geom name="{name}" type="cylinder" '
            f'size="{radius} {half_height}" '
            f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
            f'rgba="{rgba}" />')


def _ellipsoid(name, role, semi, pos, rgba):
    return (f'    <geom name="{name}" type="ellipsoid" '
            f'size="{semi[0]} {semi[1]} {semi[2]}" '
            f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
            f'rgba="{rgba}" />')


def _gt_object(role, kind, pos_xyz, dims, extra=None):
    obj = {
        "role": role,
        "type": kind,
        "position_xy_m": [round(float(v), 4) for v in pos_xyz[:2]],
        "position_xyz_m": [round(float(v), 4) for v in pos_xyz],
        "dimensions_xyz_m": [round(float(v), 4) for v in dims],
    }
    if extra:
        obj.update(extra)
    return obj


# ---------------------------------------------------------------------------
# Scene definitions. Each returns (geoms_xml, gt_objects, target_block).
# Target always centered near origin on its support.

def _n1_socle():
    objects = {}
    geoms = []
    # pedestal: 0.35 x 0.35 x 0.35 support, top at z=0.35
    objects["pedestal"] = _gt_object(
        "support", "box", (0.0, 0.0, 0.175), (0.35, 0.35, 0.35))
    geoms.append(_box("v3_pedestal", "support", (0.175, 0.175, 0.175),
                      (0.0, 0.0, 0.175), ROLE_RGBA["support"]))
    # target: cylinder r=0.06 h=0.16 on the pedestal, z 0.35..0.51
    objects["cible"] = _gt_object(
        "target", "cylinder", (0.0, 0.0, 0.43), (0.12, 0.12, 0.16),
        {"radius_m": 0.06, "height_m": 0.16})
    geoms.append(_cyl("v3_cible", "target", 0.06, 0.08,
                      (0.0, 0.0, 0.43), ROLE_RGBA["target"]))
    # one obstacle partially masking the target from some azimuths
    objects["obstacle_cube"] = _gt_object(
        "obstacle", "box", (0.75, 0.25, 0.20), (0.28, 0.28, 0.40))
    geoms.append(_box("v3_obstacle_cube", "obstacle", (0.14, 0.14, 0.20),
                      (0.75, 0.25, 0.20), ROLE_RGBA["obstacle"]))
    target = {"name": "cible", "center_xyz_m": [0.0, 0.0, 0.43],
              "bounding_radius_m": 0.18,
              "unobservable": "bottom face on the pedestal: never visible"}
    return geoms, objects, target


def _n2_obstacles():
    geoms, objects, target = _n1_socle()
    objects["obstacle_cyl"] = _gt_object(
        "obstacle", "cylinder", (-0.75, 0.65, 0.275), (0.22, 0.22, 0.55),
        {"radius_m": 0.11, "height_m": 0.55})
    geoms.append(_cyl("v3_obstacle_cyl", "obstacle", 0.11, 0.275,
                      (-0.75, 0.65, 0.275), ROLE_RGBA["obstacle"]))
    objects["obstacle_bloc"] = _gt_object(
        "obstacle", "box", (-0.55, -0.75, 0.09), (0.55, 0.30, 0.18))
    geoms.append(_box("v3_obstacle_bloc", "obstacle", (0.275, 0.15, 0.09),
                      (-0.55, -0.75, 0.09), ROLE_RGBA["obstacle"]))
    objects["obstacle_irregulier"] = _gt_object(
        "obstacle", "ellipsoid", (0.55, -0.70, 0.10), (0.36, 0.24, 0.20))
    geoms.append(_ellipsoid("v3_obstacle_irregulier", "obstacle",
                            (0.18, 0.12, 0.10), (0.55, -0.70, 0.10),
                            ROLE_RGBA["obstacle"]))
    # OCCLUDER between the orbit and the target (0.12 m gap): 0.70 m tall,
    # 0.5 m wide, at 0.16 m from the target axis. The camera looks down from
    # ~1.27 m: the sight line to the target crosses the wall plane at
    # z = 0.54..0.73 depending on the view radius — BELOW the 0.70 m top for
    # every valid orbit radius. The +x side is genuinely occulted.
    objects["masque"] = _gt_object(
        "obstacle", "box", (0.17, 0.0, 0.35), (0.04, 0.50, 0.70))
    geoms.append(_box("v3_masque", "obstacle", (0.02, 0.25, 0.35),
                      (0.17, 0.0, 0.35), ROLE_RGBA["obstacle"]))
    return geoms, objects, target


def _n3_encombre():
    objects = {}
    geoms = []
    # table as support: 0.80 x 0.80 x 0.45, top at z=0.45
    objects["table"] = _gt_object(
        "support", "box", (0.0, 0.0, 0.225), (0.80, 0.80, 0.45))
    geoms.append(_box("v3_table", "support", (0.40, 0.40, 0.225),
                      (0.0, 0.0, 0.225), ROLE_RGBA["support"]))
    # target: red box on the table, z 0.45..0.65
    objects["cible"] = _gt_object(
        "target", "box", (0.0, 0.0, 0.55), (0.12, 0.08, 0.20))
    geoms.append(_box("v3_cible", "target", (0.06, 0.04, 0.10),
                      (0.0, 0.0, 0.55), ROLE_RGBA["target"]))
    # close neighbour ON the table (contamination risk for the selection)
    objects["voisin_table"] = _gt_object(
        "obstacle", "box", (0.26, 0.10, 0.51), (0.15, 0.15, 0.12))
    geoms.append(_box("v3_voisin_table", "obstacle", (0.075, 0.075, 0.06),
                      (0.26, 0.10, 0.51), ROLE_RGBA["obstacle"]))
    # floor clutter around the table
    objects["caisse_sol"] = _gt_object(
        "obstacle", "box", (0.95, -0.55, 0.15), (0.30, 0.30, 0.30))
    geoms.append(_box("v3_caisse_sol", "obstacle", (0.15, 0.15, 0.15),
                      (0.95, -0.55, 0.15), ROLE_RGBA["obstacle"]))
    objects["mur_crop"] = _gt_object(
        "obstacle", "box", (-0.95, 0.60, 0.30), (0.50, 0.10, 0.60))
    geoms.append(_box("v3_mur_crop", "obstacle", (0.25, 0.05, 0.30),
                      (-0.95, 0.60, 0.30), ROLE_RGBA["obstacle"]))
    target = {"name": "cible", "center_xyz_m": [0.0, 0.0, 0.55],
              "bounding_radius_m": 0.16,
              "unobservable": "bottom face on the table: never visible"}
    return geoms, objects, target


SCENES = {
    "n1_socle": _n1_socle,
    "n2_obstacles": _n2_obstacles,
    "n3_encombre": _n3_encombre,
}


def build_v3_scene(name: str, out_dir: Path | None = None):
    """Compose a V3 scene XML + ground truth. Returns (xml_path, gt_path)."""
    if name not in SCENES:
        raise ValueError(f"unknown V3 scene: {name} (known: {sorted(SCENES)})")
    geoms_xml, objects, target = SCENES[name]()

    tree = ET.parse(BASE_SCENE)
    root = tree.getroot()
    meshdir = root.find("compiler").get("meshdir")
    abs_meshdir = (BASE_SCENE.parent / meshdir).resolve()
    root.find("compiler").set("meshdir", str(abs_meshdir))
    scene_body = None
    for body in root.iter("worldbody"):
        if any(g.get("name") == "floor" for g in body.findall("geom")):
            scene_body = body
            break
    if scene_body is None:
        raise RuntimeError("floor worldbody not found in the walker scene")
    for geom in list(scene_body.findall("geom")):
        if geom.get("name") == "pipeline_test_box":
            scene_body.remove(geom)
    for line in geoms_xml:
        scene_body.append(ET.fromstring(line))

    out_dir = Path(out_dir or (V3_OUT_DIR / name))
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "scene.xml"
    tree.write(xml_path, encoding="unicode")

    gt = {
        "scene": {"name": name,
                  "base_scene": str(BASE_SCENE),
                  "note": "models/ never modified; runtime composition"},
        "target": target,
        "objects": objects,
    }
    gt_path = out_dir / "ground_truth.yaml"
    gt_path.write_text(yaml.safe_dump(gt, sort_keys=False))
    return xml_path, gt_path
