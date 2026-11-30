"""V2 per-scan delivery folder (Phase 8): geometry/ color/ texture/
metadata/ written next to the primary mesh; each artifact only if its
data is available. Texture skipped (never faked) above 100k triangles.
"""
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d

from g1_recon.mesh_ops import mesh_color_stats, write_json
from g1_recon.mesh_quality import geometry_topology


def intrinsic_matrix(intrinsic):
    """3x3 K from an Open3D PinholeCameraIntrinsic or a plain array."""
    if hasattr(intrinsic, "intrinsic_matrix"):
        return np.asarray(intrinsic.intrinsic_matrix, dtype=np.float64)
    return np.asarray(intrinsic, dtype=np.float64)


def v2_exports(output_dir, raw_mesh, clean_mesh, entries, intrinsic, cfg,
               scan_metrics=None, trajectory_metrics=None,
               clean_filename="box_model.ply", bake_texture=True):
    """Write the organized delivery folder; safe to call with minimal data.

    entries: list of (rgb, depth_m, map_to_camera) scan views (may be []).
    clean_filename: name of the already-written clean mesh in output_dir
    (box_model.ply for object runs, zone_context.ply for zone runs).
    bake_texture=False skips texture baking entirely (reported honestly).
    """
    output_dir = Path(output_dir)
    geometry_dir = output_dir / "geometry"
    geometry_dir.mkdir(exist_ok=True)

    o3d.io.write_triangle_mesh(str(geometry_dir / "mesh_raw.ply"), raw_mesh)
    shutil.copyfile(output_dir / clean_filename,
                    geometry_dir / "mesh_clean.ply")
    # V5.2 honesty: for zone runs the integration region already equals the
    # crop bounding box (the crop is then a no-op), and the vertex-color
    # export is a byte copy of the TSDF mesh (it carries RGB8 vertex colors
    # by construction). Equal SHA-256 across the three PLY files is therefore
    # expected and must be reported, not hidden.
    raw_eq_clean = (geometry_topology(raw_mesh)["vertices"] ==
                    geometry_topology(clean_mesh)["vertices"])
    write_json(geometry_dir / "mesh_metrics.json", {
        "raw_tsdf": geometry_topology(raw_mesh),
        "clean": geometry_topology(clean_mesh),
        "raw_equals_clean": bool(raw_eq_clean),
        "raw_equals_clean_reason":
            "the TSDF integration region is already bounded to the "
            "delivery crop area, so no additional cleaning changes the mesh"
            if raw_eq_clean else None,
        "composite_formula": "0.30*compl5 + 0.25*exp(-P95/10mm) + "
                             "0.20*exp(-dim_err/5) + 0.15*(1-flakes) + "
                             "0.10*exp(-open_edges/0.10)",
    })

    color_dir = output_dir / "color"
    color_dir.mkdir(exist_ok=True)
    shutil.copyfile(output_dir / clean_filename,
                    color_dir / "mesh_vertex_color.ply")
    # V5.2: the vertex-color artifact IS the TSDF mesh (RGB8 colors are
    # integrated in the volume itself); state it so the identical SHA-256
    # with geometry/mesh_clean.ply is understood, not suspected.
    write_json(color_dir / "color_metrics.json", {
        **mesh_color_stats(clean_mesh),
        "vertex_color_is_copy": True,
        "vertex_color_source": clean_filename,
    })

    texture_dir = output_dir / "texture"
    texture_dir.mkdir(exist_ok=True)
    texture_metrics = None
    if not bake_texture:
        texture_metrics = {"skipped": True,
                           "reason": "texture baking disabled for this scan "
                                     "type (whole-zone mesh above the baker "
                                     "budget)"}
    elif entries and len(clean_mesh.triangles) > 0:
        from g1_recon.texture_bake import bake
        k = intrinsic_matrix(intrinsic)
        texture_metrics = bake(
            clean_mesh, entries, k,
            str(texture_dir / "mesh_textured.obj"),
            str(texture_dir / "mesh_textured.mtl"),
            str(texture_dir / "texture.png"))
    write_json(texture_dir / "texture_metrics.json",
               texture_metrics if texture_metrics is not None
               else {"skipped": True,
                     "reason": "no scan views available for texture baking"})

    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(exist_ok=True)
    k = intrinsic_matrix(intrinsic)
    write_json(metadata_dir / "camera_intrinsics.json", {
        "width": int(getattr(intrinsic, "width", 0) or 0),
        "height": int(getattr(intrinsic, "height", 0) or 0),
        "fx": float(k[0, 0]), "fy": float(k[1, 1]),
        "cx": float(k[0, 2]), "cy": float(k[1, 2]),
    })
    if entries:
        write_json(metadata_dir / "poses.json", {
            "convention": "camera pose in map (camera->map, TF map->camera "
                          "as recorded), 4x4; Open3D extrinsic = inv(M); "
                          "project map->camera with p_cam = (p-t) @ R.T",
            "views": [
                {"view": i,
                 "map_to_camera": np.asarray(m).round(6).tolist()}
                for i, (_, _, m) in enumerate(entries)
            ],
        })
    if scan_metrics:
        write_json(metadata_dir / "scan_metrics.json", scan_metrics)
    if trajectory_metrics:
        write_json(metadata_dir / "trajectory_metrics.json",
                   trajectory_metrics)
