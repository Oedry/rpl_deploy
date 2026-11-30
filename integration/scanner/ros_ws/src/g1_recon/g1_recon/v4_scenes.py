"""V4 scenes F1-F5 + F9: progressive realism, composed at runtime.

Same contract as v3_scenes.py (walker scene NEVER modified; XML + ground
truth written under data/v4_scenes/<name>/; roles target/support/obstacle;
0.42 m margin intangible in the navigation helpers). New in V4:
  - scenes may place LIBRARY objects (assets/object_library, textured OBJ,
    meters) as target or obstacle; the GT carries the library metadata
    (dims, license) and the collision proxy stays a simple primitive so
    simulation performance never depends on the 16k visual detail;
  - f1 has NO support: the target stands on the floor;
  - every scene declares "expectations" for later reconstruction reports
    (which faces are observable, which are declared unobservable).

Seeds are fixed: the composition is deterministic (no randomness).
"""

from __future__ import annotations

from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)

import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from g1_recon.v3_scenes import (
    BASE_SCENE,
    ROLE_RGBA,
    _box,
    _cyl,
    _gt_object,
)

V4_OUT_DIR = Path(f"{G1_SCANNER_ROOT}/data/v4_scenes")
LIBRARY_DIR = Path(f"{G1_SCANNER_ROOT}/assets/object_library")


def _library_metadata(name):
    metadata = yaml.safe_load(
        (LIBRARY_DIR / name / "metadata.yaml").read_text())
    return metadata


def _library_asset_xml(name):
    metadata = _library_metadata(name)
    return (f'    <mesh name="v4_{name}" '
            f'file="{LIBRARY_DIR / name / "visual.obj"}" />')


def _library_geom(name, role, pos, rgba=None):
    return (f'    <geom name="v4_{name}" type="mesh" mesh="v4_{name}" '
            f'pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
            f'rgba="{rgba or ROLE_RGBA[role]}" />')


def _obj_min_z(path: Path) -> float:
    """Local min-z of an OBJ mesh (read from its 'v ' lines, no heavy import).

    V5.2: library meshes are NOT necessarily centered on their origin —
    025_mug is bottom-anchored (local bbox z = [-0.0005, +0.0808]). Placing
    it at top_of_support + height/2 (as if centered) left it floating ~4 cm
    above the pedestal in f9, which the reconstruction then faithfully
    reproduced as a gap. Support-anchored placement must use the real local
    min-z, never the bbox height.
    """
    zmin = None
    with open(path, "r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("v "):
                z = float(line.split()[3])
                zmin = z if zmin is None else min(zmin, z)
    if zmin is None:
        raise ValueError(f"no vertices found in {path}")
    return zmin


def np_half_diag(dims):
    import math
    return math.sqrt(sum(float(v) ** 2 for v in dims)) / 2.0


def _pedestal(geoms, objects, top_z=0.35):
    objects["pedestal"] = _gt_object(
        "support", "box", (0.0, 0.0, top_z / 2), (0.35, 0.35, top_z))
    geoms.append(_box("v4_pedestal", "support", (0.175, 0.175, top_z / 2),
                      (0.0, 0.0, top_z / 2), ROLE_RGBA["support"]))


# ---------------------------------------------------------------------------
# F1: single object on the FLOOR (no support: the bottom face IS visible
# from a low grazing angle — the only scene where it can be).
def _f1_sol():
    objects, geoms = {}, []
    dims = (0.20, 0.12, 0.08)
    objects["cible"] = _gt_object(
        "target", "box", (0.0, 0.0, 0.04), dims)
    geoms.append(_box("v4_cible", "target", (0.10, 0.06, 0.04),
                      (0.0, 0.0, 0.04), ROLE_RGBA["target"]))
    target = {"name": "cible", "center_xyz_m": [0.0, 0.0, 0.04],
              "bounding_radius_m": 0.13,
              "unobservable": "none declared (object on the floor)"}
    return geoms, objects, target


def _f2_socle():
    geoms = []
    objects = {}
    _pedestal(geoms, objects)
    objects["cible"] = _gt_object(
        "target", "cylinder", (0.0, 0.0, 0.43), (0.12, 0.12, 0.16),
        {"radius_m": 0.06, "height_m": 0.16})
    geoms.append(_cyl("v4_cible", "target", 0.06, 0.08, (0.0, 0.0, 0.43),
                      ROLE_RGBA["target"]))
    target = {"name": "cible", "center_xyz_m": [0.0, 0.0, 0.43],
              "bounding_radius_m": 0.12,
              "unobservable": "bottom face on the pedestal: never visible"}
    return geoms, objects, target


def _f3_socle_obstacle_lateral():
    geoms, objects, target = _f2_socle()
    objects["obstacle_cube"] = _gt_object(
        "obstacle", "box", (0.75, 0.25, 0.20), (0.28, 0.28, 0.40))
    geoms.append(_box("v4_obstacle_cube", "obstacle", (0.14, 0.14, 0.20),
                      (0.75, 0.25, 0.20), ROLE_RGBA["obstacle"]))
    return geoms, objects, target


def _f4_obstacles_multiples():
    geoms, objects, target = _f3_socle_obstacle_lateral()
    objects["obstacle_cyl"] = _gt_object(
        "obstacle", "cylinder", (-0.80, 0.55, 0.20), (0.22, 0.22, 0.40),
        {"radius_m": 0.11, "height_m": 0.40})
    geoms.append(_cyl("v4_obstacle_cyl", "obstacle", 0.11, 0.20,
                      (-0.80, 0.55, 0.20), ROLE_RGBA["obstacle"]))
    objects["obstacle_bloc"] = _gt_object(
        "obstacle", "box", (-0.60, -0.80, 0.09), (0.55, 0.30, 0.18))
    geoms.append(_box("v4_obstacle_bloc", "obstacle", (0.275, 0.15, 0.09),
                      (-0.60, -0.80, 0.09), ROLE_RGBA["obstacle"]))
    objects["obstacle_irregulier"] = _gt_object(
        "obstacle", "ellipsoid", (0.60, -0.75, 0.10), (0.36, 0.24, 0.20))
    geoms.append(
        f'    <geom name="v4_obstacle_irregulier" type="ellipsoid" '
        f'size="0.18 0.12 0.10" pos="0.60 -0.75 0.10" '
        f'rgba="{ROLE_RGBA["obstacle"]}" />')
    return geoms, objects, target


def _f5_tailles_variees():
    """Several objects of different sizes on the floor: the target is the
    SMALL red box; the two distractors must stay out of the reconstruction."""
    objects, geoms = {}, []
    objects["cible"] = _gt_object(
        "target", "box", (0.0, 0.0, 0.05), (0.12, 0.08, 0.10))
    geoms.append(_box("v4_cible", "target", (0.06, 0.04, 0.05),
                      (0.0, 0.0, 0.05), ROLE_RGBA["target"]))
    objects["distracteur_grand"] = _gt_object(
        "obstacle", "box", (0.85, 0.0, 0.25), (0.40, 0.40, 0.50))
    geoms.append(_box("v4_distracteur_grand", "obstacle",
                      (0.20, 0.20, 0.25), (0.85, 0.0, 0.25),
                      ROLE_RGBA["obstacle"]))
    objects["distracteur_petit"] = _gt_object(
        "obstacle", "box", (0.45, 0.55, 0.05), (0.10, 0.10, 0.10))
    geoms.append(_box("v4_distracteur_petit", "obstacle",
                      (0.05, 0.05, 0.05), (0.45, 0.55, 0.05),
                      ROLE_RGBA["obstacle"]))
    target = {"name": "cible", "center_xyz_m": [0.0, 0.0, 0.05],
              "bounding_radius_m": 0.09,
              "unobservable": "bottom face on the floor: grazing only"}
    return geoms, objects, target


def _f9_realiste_socle():
    """F9: textured LIBRARY object (mug: handle + concavity) on the
    pedestal. The GT carries the library metadata."""
    geoms = []
    objects = {}
    _pedestal(geoms, objects)
    name = "025_mug"
    metadata = _library_metadata(name)
    dims = metadata["bbox_m"]
    # V5.2: anchor the mesh BOTTOM on the pedestal top (0.35). The mug OBJ
    # is bottom-anchored, so pos_z = top - local_min_z (was 0.35 + h/2,
    # which left the mug floating ~4 cm: see _obj_min_z docstring).
    local_z_min = _obj_min_z(LIBRARY_DIR / name / "visual.obj")
    pos = (0.0, 0.0, 0.35 - local_z_min)
    objects[name] = _gt_object(
        "target", "mesh", pos, dims, {
            "library_id": name,
            "license": metadata["license"],
            "collision_proxy": "convex hull (MuJoCo default for meshes)",
        })
    geoms.append(_library_geom(name, "target", pos))
    target = {"name": name, "center_xyz_m": [round(v, 4) for v in pos],
              "bounding_radius_m": float(np_half_diag(dims)),
              "unobservable": "bottom + inside of the cup: never visible",
              "library_id": name}
    return geoms, objects, target


def _f6_masque_partiel():
    """F6: a LOW box right in front of the target blocks the lower part of
    one side (occlusion case): some sectors need the V3-D polar lift."""
    geoms, objects, target = _f2_socle()
    objects["obstacle_masque"] = _gt_object(
        "obstacle", "box", (0.45, 0.0, 0.10), (0.30, 0.20, 0.20))
    geoms.append(_box("v4_obstacle_masque", "obstacle",
                      (0.15, 0.10, 0.10), (0.45, 0.0, 0.10),
                      ROLE_RGBA["obstacle"]))
    return geoms, objects, target


def _f7_irregulier():
    """F7: irregular (ellipsoid) target directly on the floor: no sharp
    edges, grazing bottom ring, curvature challenges the TSDF."""
    objects, geoms = {}, []
    objects["cible"] = _gt_object(
        "target", "ellipsoid", (0.0, 0.0, 0.11), (0.30, 0.22, 0.22))
    geoms.append(
        f'    <geom name="v4_cible" type="ellipsoid" '
        f'size="0.15 0.11 0.11" pos="0.0 0.0 0.11" '
        f'rgba="{ROLE_RGBA["target"]}" />')
    target = {"name": "cible", "center_xyz_m": [0.0, 0.0, 0.11],
              "bounding_radius_m": 0.15,
              "unobservable": "thin grazing bottom ring on the floor"}
    return geoms, objects, target


def _f8_encombre():
    """F8: cluttered — five obstacles around the target, two clearance
    circles OVERLAP on the south side: some zones may be unreachable,
    the planner must stop cleanly instead of forcing through."""
    geoms, objects, target = _f2_socle()
    objects["obstacle_a"] = _gt_object(
        "obstacle", "box", (0.70, 0.30, 0.15), (0.30, 0.30, 0.30))
    geoms.append(_box("v4_obstacle_a", "obstacle", (0.15, 0.15, 0.15),
                      (0.70, 0.30, 0.15), ROLE_RGBA["obstacle"]))
    objects["obstacle_b"] = _gt_object(
        "obstacle", "box", (0.62, -0.42, 0.15), (0.30, 0.30, 0.30))
    geoms.append(_box("v4_obstacle_b", "obstacle", (0.15, 0.15, 0.15),
                      (0.62, -0.42, 0.15), ROLE_RGBA["obstacle"]))
    objects["obstacle_c"] = _gt_object(
        "obstacle", "cylinder", (-0.75, 0.45, 0.20), (0.24, 0.24, 0.40),
        {"radius_m": 0.12, "height_m": 0.40})
    geoms.append(_cyl("v4_obstacle_c", "obstacle", 0.12, 0.20,
                      (-0.75, 0.45, 0.20), ROLE_RGBA["obstacle"]))
    objects["obstacle_d"] = _gt_object(
        "obstacle", "box", (-0.70, -0.55, 0.10), (0.40, 0.40, 0.20))
    geoms.append(_box("v4_obstacle_d", "obstacle", (0.20, 0.20, 0.10),
                      (-0.70, -0.55, 0.10), ROLE_RGBA["obstacle"]))
    objects["obstacle_e"] = _gt_object(
        "obstacle", "cylinder", (0.05, 0.90, 0.15), (0.18, 0.18, 0.30),
        {"radius_m": 0.09, "height_m": 0.30})
    geoms.append(_cyl("v4_obstacle_e", "obstacle", 0.09, 0.15,
                      (0.05, 0.90, 0.15), ROLE_RGBA["obstacle"]))
    return geoms, objects, target


def _f10_mixte():
    """F10: mixed — cylinder target on the pedestal, two distractor boxes
    of different sizes nearby, one cylinder: isolation + crop precision."""
    geoms, objects, target = _f2_socle()
    objects["distracteur_a"] = _gt_object(
        "obstacle", "box", (0.80, 0.10, 0.20), (0.40, 0.40, 0.40))
    geoms.append(_box("v4_distracteur_a", "obstacle", (0.20, 0.20, 0.20),
                      (0.80, 0.10, 0.20), ROLE_RGBA["obstacle"]))
    objects["distracteur_b"] = _gt_object(
        "obstacle", "box", (0.40, 0.60, 0.04), (0.14, 0.10, 0.08))
    geoms.append(_box("v4_distracteur_b", "obstacle", (0.07, 0.05, 0.04),
                      (0.40, 0.60, 0.04), ROLE_RGBA["obstacle"]))
    objects["distracteur_c"] = _gt_object(
        "obstacle", "cylinder", (-0.65, -0.35, 0.15), (0.20, 0.20, 0.30),
        {"radius_m": 0.10, "height_m": 0.30})
    geoms.append(_cyl("v4_distracteur_c", "obstacle", 0.10, 0.15,
                      (-0.65, -0.35, 0.15), ROLE_RGBA["obstacle"]))
    return geoms, objects, target


SCENES = {
    "f1_sol": _f1_sol,
    "f2_socle": _f2_socle,
    "f3_socle_obstacle_lateral": _f3_socle_obstacle_lateral,
    "f4_obstacles_multiples": _f4_obstacles_multiples,
    "f5_tailles_variees": _f5_tailles_variees,
    "f6_masque_partiel": _f6_masque_partiel,
    "f7_irregulier": _f7_irregulier,
    "f8_encombre": _f8_encombre,
    "f9_realiste_socle": _f9_realiste_socle,
    "f10_mixte": _f10_mixte,
}

EXPECTATIONS = {
    "f1_sol": "all faces observable except a thin grazing bottom ring",
    "f2_socle": "bottom face declared unobservable; 12/12 sectors reachable",
    "f3_socle_obstacle_lateral": "bottom unobservable; sectors facing the "
                                  "cube need far viewpoints (V3-D lift)",
    "f4_obstacles_multiples": "several blocked arcs; expect 11-12/12 with "
                              "recovery; obstacles never touched",
    "f5_tailles_variees": "small target near two distractors: the crop must "
                          "exclude distractors (selection precision)",
    "f6_masque_partiel": "low obstacle in front: lower band of one side "
                         "occluded; expect 11-12/12 with sector lift",
    "f7_irregulier": "irregular curved target: grazing bottom ring, no "
                     "planar faces; TSDF curvature handling",
    "f8_encombre": "cluttered: overlapping clearance circles on the south; "
                   "some sectors may be UNREACHABLE — clean stop expected",
    "f9_realiste_socle": "textured realistic object: handle + concavity "
                         "challenge TSDF; bottom and inside unobservable",
    "f10_mixte": "target on pedestal + three distractors: isolation and "
                 "sub-region crop precision",
}


def build_v4_scene(name: str, out_dir: Path | None = None):
    """Compose a V4 scene XML + ground truth. Returns (xml_path, gt_path)."""
    if name not in SCENES:
        raise ValueError(f"unknown V4 scene: {name} (known: {sorted(SCENES)})")
    geoms_xml, objects, target = SCENES[name]()

    tree = ET.parse(BASE_SCENE)
    root = tree.getroot()
    meshdir = root.find("compiler").get("meshdir")
    abs_meshdir = (BASE_SCENE.parent / meshdir).resolve()
    root.find("compiler").set("meshdir", str(abs_meshdir))
    # library mesh assets
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for line in geoms_xml:
        if 'type="mesh"' in line:
            lib_name = line.split('mesh="v4_')[1].split('"')[0]
            asset.append(ET.fromstring(_library_asset_xml(lib_name)))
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

    out_dir = Path(out_dir or (V4_OUT_DIR / name))
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "scene.xml"
    tree.write(xml_path, encoding="unicode")

    gt = {
        "scene": {"name": name,
                  "base_scene": str(BASE_SCENE),
                  "note": "models/ never modified; runtime composition",
                  "expectations": EXPECTATIONS[name],
                  "seed": "fixed (deterministic composition)"},
        "target": target,
        "objects": objects,
    }
    gt_path = out_dir / "ground_truth.yaml"
    gt_path.write_text(yaml.safe_dump(gt, sort_keys=False))
    return xml_path, gt_path
