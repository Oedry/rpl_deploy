"""Mission 9: zone scenes composed at runtime, never inside models/.

Builds a 4 m x 4 m zone on top of the walker pipeline scene
(g1_pipeline_test.xml): the test box is replaced by seeded zone objects
(cylinder + ogive, three crates, one wall). Ground truth (dimensions,
positions, reference distances) is written next to the scene XML and is
used ONLY for evaluation.

MuJoCo has no cone primitive: the ogive is an ellipsoid. This deviation is
recorded in the ground truth (ogive_semi_axes_m) and in docs/DECISIONS.md.
"""

from __future__ import annotations

from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

BASE_SCENE = Path(f"{G1_SCANNER_ROOT}/ros_ws/src/g1_recon/models/g1_pipeline_test.xml")
ZONE_OUT_DIR = Path(f"{G1_SCANNER_ROOT}/data/zone_scenes")

ZONE_HALF = 2.0  # 4 m x 4 m zone centered on origin

# Reference objects (<= 0.5 m): the three crates. Dimensions in meters.
CRATES = {
    "caisse_1": (0.40, 0.30, 0.25),
    "caisse_2": (0.50, 0.50, 0.30),
    "caisse_3": (0.30, 0.30, 0.50),
}

# Non-reference object: cylindrical mast with ogive top.
FUT_RADIUS = 0.055
FUT_HEIGHT = 0.90
OGIVE_SEMI_HEIGHT = 0.10

WALL_SIZE = (1.00, 0.05, 0.60)  # 2.0 x 0.1 x 1.2 m


def _geom_ellipsis_half_sizes(full_dims):
    return [d / 2.0 for d in full_dims]


def _layout(seed: int, variant: str):
    """Seeded XY layout inside the zone. Returns dict name -> (x, y)."""
    rng = np.random.default_rng(seed)
    if variant == "A":
        # Flat zone: generous spacing, jitter up to 0.3 m.
        base = {
            "fut": (0.0, 0.0),
            "caisse_1": (-1.2, 0.6),
            "caisse_2": (0.9, 0.9),
            "caisse_3": (1.1, -0.8),
        }
        jitter = 0.3
    elif variant == "B":
        # Disorder: caisse_2 touches caisse_1, caisse_3 is partially masked
        # behind the mast (0.05 m gap), wall clearance zero for caisse_1.
        base = {
            "fut": (0.0, 0.0),
            "caisse_1": (-1.2, 0.6),
            "caisse_2": (-0.9, 0.6),  # touches caisse_1 (edge gap 0)
            "caisse_3": (0.075, 0.05),  # masked behind the mast
        }
        jitter = 0.05
    else:
        raise ValueError(f"unknown zone variant: {variant}")

    positions = {}
    for name, (x, y) in base.items():
        dx, dy = rng.uniform(-jitter, jitter, size=2)
        positions[name] = (float(x + dx), float(y + dy))
    return positions


def _xy_gap(aabb_a, aabb_b) -> float:
    """Positive separation along the loosest axis; 0 means touching."""
    gaps = []
    for axis in (0, 1):
        lo_a, hi_a = aabb_a[axis]
        lo_b, hi_b = aabb_b[axis]
        gaps.append(max(lo_a, lo_b) - min(hi_a, hi_b))
    return max(gaps)


def _aabb_xy(name: str, pos) -> tuple:
    if name == "fut":
        r = FUT_RADIUS
        return ((pos[0] - r, pos[0] + r), (pos[1] - r, pos[1] + r))
    if name == "caisse_1":
        return ((pos[0] - 0.20, pos[0] + 0.20), (pos[1] - 0.15, pos[1] + 0.15))
    if name == "caisse_2":
        return ((pos[0] - 0.25, pos[0] + 0.25), (pos[1] - 0.25, pos[1] + 0.25))
    if name == "caisse_3":
        return ((pos[0] - 0.15, pos[0] + 0.15), (pos[1] - 0.15, pos[1] + 0.15))
    raise KeyError(name)


def build_zone_scene(seed: int, variant: str, out_dir: Path | None = None):
    """Compose the zone scene XML and ground truth. Returns (xml_path, gt_path).

    The walker XML is never modified: a copy is written under out_dir with
    the pipeline test box replaced by the zone objects.
    """
    if variant not in ("A", "B"):
        raise ValueError(f"unknown zone variant: {variant}")
    positions = _layout(seed, variant)

    tree = ET.parse(BASE_SCENE)
    root = tree.getroot()
    # The base scene uses a relative meshdir; the runtime copy lives under
    # data/zone_scenes/, so rewrite it as an absolute path (models/ untouched).
    meshdir = root.find("compiler").get("meshdir")
    abs_meshdir = (BASE_SCENE.parent / meshdir).resolve()
    root.find("compiler").set("meshdir", str(abs_meshdir))
    zone_body = None
    for body in root.iter("worldbody"):
        geoms = [g.get("name") for g in body.findall("geom")]
        if "floor" in geoms:
            zone_body = body
            break
    if zone_body is None:
        raise RuntimeError("floor worldbody not found in the walker scene")
    for geom in list(zone_body.findall("geom")):
        if geom.get("name") == "pipeline_test_box":
            zone_body.remove(geom)

    objects_xml = []
    x, y = positions["fut"]
    objects_xml.append(
        f'    <geom name="zone_fut_cyl" type="cylinder" size="{FUT_RADIUS} '
        f'{FUT_HEIGHT / 2.0}" pos="{x:.4f} {y:.4f} {FUT_HEIGHT / 2.0:.4f}" '
        f'rgba="0.75 0.75 0.78 1" />'
    )
    ogive_z = FUT_HEIGHT + OGIVE_SEMI_HEIGHT
    objects_xml.append(
        f'    <geom name="zone_fut_ogive" type="ellipsoid" size="{FUT_RADIUS} '
        f'{FUT_RADIUS} {OGIVE_SEMI_HEIGHT}" pos="{x:.4f} {y:.4f} {ogive_z:.4f}" '
        f'rgba="0.75 0.75 0.78 1" />'
    )
    crate_rgba = {
        "caisse_1": "0.85 0.55 0.15 1",
        "caisse_2": "0.20 0.60 0.30 1",
        "caisse_3": "0.30 0.40 0.85 1",
    }
    for crate in ("caisse_1", "caisse_2", "caisse_3"):
        dims = CRATES[crate]
        hx, hy, hz = _geom_ellipsis_half_sizes(dims)
        x, y = positions[crate]
        objects_xml.append(
            f'    <geom name="zone_{crate}" type="box" size="{hx} {hy} {hz}" '
            f'pos="{x:.4f} {y:.4f} {hz:.4f}" rgba="{crate_rgba[crate]}" />'
        )
    wall_x, wall_y = 0.0, ZONE_HALF - WALL_SIZE[1]
    objects_xml.append(
        f'    <geom name="zone_wall" type="box" size="{WALL_SIZE[0]} '
        f'{WALL_SIZE[1]} {WALL_SIZE[2]}" '
        f'pos="{wall_x:.4f} {wall_y + WALL_SIZE[1]:.4f} {WALL_SIZE[2]:.4f}" '
        f'rgba="0.55 0.55 0.58 1" />'
    )
    for line in objects_xml:
        zone_body.append(ET.fromstring(line))

    out_dir = Path(out_dir or (ZONE_OUT_DIR / f"zone_{variant}_seed{seed}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "scene.xml"
    tree.write(xml_path, encoding="unicode")

    gt = {
        "zone": {
            "x_min": -ZONE_HALF,
            "x_max": ZONE_HALF,
            "y_min": -ZONE_HALF,
            "y_max": ZONE_HALF,
        },
        "variant": variant,
        "seed": int(seed),
        "objects": {
            "fut": {
                "type": "cylinder_with_ogive",
                "note": "MuJoCo has no cone primitive; ogive is an ellipsoid",
                "position_xy_m": [round(v, 4) for v in positions["fut"]],
                "radius_m": FUT_RADIUS,
                "height_m": FUT_HEIGHT,
                "ogive_semi_axes_m": [FUT_RADIUS, OGIVE_SEMI_HEIGHT],
                "total_height_m": FUT_HEIGHT + 2 * OGIVE_SEMI_HEIGHT,
            },
            "caisse_1": {
                "type": "box",
                "position_xy_m": [round(v, 4) for v in positions["caisse_1"]],
                "dimensions_xyz_m": list(CRATES["caisse_1"]),
            },
            "caisse_2": {
                "type": "box",
                "position_xy_m": [round(v, 4) for v in positions["caisse_2"]],
                "dimensions_xyz_m": list(CRATES["caisse_2"]),
            },
            "caisse_3": {
                "type": "box",
                "position_xy_m": [round(v, 4) for v in positions["caisse_3"]],
                "dimensions_xyz_m": list(CRATES["caisse_3"]),
            },
            "wall": {
                "type": "box",
                "position_xyz_m": [
                    round(wall_x, 4),
                    round(wall_y + WALL_SIZE[1], 4),
                    round(WALL_SIZE[2], 4),
                ],
                "dimensions_xyz_m": [2 * WALL_SIZE[0], 2 * WALL_SIZE[1],
                                     2 * WALL_SIZE[2]],
            },
        },
        "reference_distances_m": {
            "caisse_1-caisse_2": round(
                float(np.hypot(*(np.array(positions["caisse_1"])
                                 - np.array(positions["caisse_2"])))), 4),
            "caisse_1-caisse_3": round(
                float(np.hypot(*(np.array(positions["caisse_1"])
                                 - np.array(positions["caisse_3"])))), 4),
            "caisse_2-caisse_3": round(
                float(np.hypot(*(np.array(positions["caisse_2"])
                                 - np.array(positions["caisse_3"])))), 4),
            "fut-caisse_1": round(
                float(np.hypot(*(np.array(positions["fut"])
                                 - np.array(positions["caisse_1"])))), 4),
        },
    }
    gt_path = out_dir / "ground_truth.yaml"
    gt_path.write_text(yaml.safe_dump(gt, sort_keys=False))
    return xml_path, gt_path


def zone_layout_gaps(seed: int, variant: str) -> dict:
    """2D gaps between zone objects; 0.0 means touching."""
    positions = _layout(seed, variant)
    names = ["fut", "caisse_1", "caisse_2", "caisse_3"]
    gaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            gaps[f"{a}-{b}"] = round(
                _xy_gap(_aabb_xy(a, positions[a]), _aabb_xy(b, positions[b])), 4)
    return gaps


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--variant", choices=("A", "B"), default="A")
    args = parser.parse_args()
    xml_path, gt_path = build_zone_scene(args.seed, args.variant)
    print(f"scene: {xml_path}")
    print(f"ground truth: {gt_path}")
    print(f"gaps: {zone_layout_gaps(args.seed, args.variant)}")
