#!/usr/bin/env python3
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
"""Mission 9, step 3: zone reconstruction with two TSDF volumes.

- context volume: voxel 1 cm, integrated over all keyframes, cropped to the
  zone polygon bounding box plus a 0.3 m margin;
- detail volume (only when a point of interest is given): voxel 3 mm,
  cropped to a cylinder around the POI;
- NO floor removal: the zone includes the ground.

Keyframe association, TF poses, sensor noise and pose drift are reused from
g1_recon.reconstruct / g1_recon.pose_refine. Memory is watched through the
container cgroup peak (memory.peak).
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

from g1_recon.pose_refine import (
    drifted_keyframe_poses,
    keyframe_clouds,
    refine_keyframe_poses,
)
from g1_recon.mesh_ops import rgb_from_image_msg, subset_mesh
from g1_recon.reconstruct import (
    camera_transform,
    nearest_header_message,
    read_messages,
    stamp_to_ns,
    timestamp_tolerances,
    transform_matrix,
)

CONTEXT_VOXEL_M = 0.01
DETAIL_VOXEL_M = 0.003
CONTEXT_MARGIN_M = 0.3
DETAIL_RADIUS_M = 0.5


def sdf_trunc_for(voxel_m):
    """Truncation = 3 voxels, floored at the existing 12 mm (code constant,
    no recon.yaml threshold is touched)."""
    return max(0.012, 3.0 * voxel_m)


def cgroup_peak_memory_bytes():
    """Container memory peak (cgroup v2 memory.peak, v1 fallback)."""
    for path in ("/sys/fs/cgroup/memory.peak",
                 "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            value = Path(path).read_text().strip()
            if value.isdigit():
                return int(value)
        except OSError:
            continue
    return None


def gather_keyframes(bag_path, config_path, stride_env="G1_ZONE_FRAME_STRIDE",
                     refine_center=None):
    cfg = yaml.safe_load(Path(config_path).read_text())
    depth_tolerance_ns, tf_tolerance_ns = timestamp_tolerances(
        cfg["reconstruction"])
    # V4.9 (lot 5) : le stride est appliqué PENDANT la lecture du bag
    # (read_messages) — le fallback sans view_event ne désérialise plus
    # que les keyframes retenues au lieu de la totalité des frames
    # (2,9 Go de RAM -> OOM kill, code -9, sur le bag fautif du 29/11).
    stride = int(os.environ.get(stride_env, "10"))
    messages = read_messages(bag_path, image_stride=stride)
    for topic in ("/camera/color/image_raw", "/camera/depth/image_rect_raw",
                  "/tf"):
        if not messages[topic]:
            raise RuntimeError(f"bag has no {topic}")
    camera_info = messages["/camera/color/camera_info"][0][1]
    k = np.asarray(camera_info.k).reshape(3, 3)

    event_records = messages["/scan/view_event"]
    if event_records:
        selected = []
        for _, event_message in event_records:
            event = json.loads(event_message.data)
            candidates = [
                record for record in messages["/camera/color/image_raw"]
                if int(event["start_ns"]) <= record[0] <= int(event["end_ns"])
            ]
            if candidates:
                selected.append(candidates[len(candidates) // 2])
    else:
        # déjà réduites au stride par read_messages (même sélection que
        # l'ancien color[::stride] : mêmes timestamps, même pas)
        selected = list(messages["/camera/color/image_raw"])
    if not selected:
        raise RuntimeError("no keyframe selected from the bag")

    entries = []
    for timestamp, color in selected:
        color_stamp_ns = stamp_to_ns(color.header.stamp)
        depth, _ = nearest_header_message(
            messages["/camera/depth/image_rect_raw"], color_stamp_ns,
            depth_tolerance_ns, lambda message: message.header.stamp)
        tf_message, _ = nearest_header_message(
            messages["/tf"], color_stamp_ns, tf_tolerance_ns,
            lambda message: camera_transform(message).header.stamp)
        map_to_camera = transform_matrix(camera_transform(tf_message).transform)
        rgb = rgb_from_image_msg(color)
        depth_array = np.frombuffer(depth.data, dtype=np.float32).reshape(
            depth.height, depth.width).copy()
        entries.append((rgb, depth_array, map_to_camera))

    drift_enabled = os.environ.get("G1_POSE_DRIFT", "") == "1"
    if drift_enabled:
        seed = int(os.environ.get("G1_SCAN_SEED", "0"))
        poses = drifted_keyframe_poses(
            [matrix for _, _, matrix in entries], seed)
        entries = [(rgb, depth_array, pose)
                   for (rgb, depth_array, _), pose in zip(entries, poses)]

    if os.environ.get("G1_USE_REFINE", "") == "1" and refine_center is not None:
        fx, fy = float(k[0, 0]), float(k[1, 1])
        cx, cy = float(k[0, 2]), float(k[1, 2])
        clouds = keyframe_clouds(
            [(rgb, depth) for rgb, depth, _ in entries],
            [matrix for _, _, matrix in entries],
            fx, fy, cx, cy, refine_center, DETAIL_RADIUS_M, None, 0.0)
        corrected, diag = refine_keyframe_poses(
            clouds, [matrix for _, _, matrix in entries])
        entries = [(rgb, depth_array, matrix)
                   for (rgb, depth_array, _), matrix in zip(entries, corrected)]
        print(f"zone_refine=keyframes={diag['keyframes']} "
              f"rejected={diag['rejected_views']} "
              f"loop_fitness={diag['loop_fitness']:.3f}", flush=True)

    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        int(camera_info.width), int(camera_info.height),
        float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))
    depth_trunc = float(cfg["render"]["far_plane_m"])
    return entries, intrinsic, depth_trunc


def stage_memory_bytes():
    try:
        return int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
    except (OSError, ValueError):
        return None


def _depth_mask_in_region(depth_array, intrinsic, map_to_camera, in_region):
    """Zero out depth pixels whose map-frame point fails in_region(x, y, z).

    Bounding the integrated points to the requested region keeps the TSDF
    volume memory bounded; the final crop keeps the same mesh area.
    """
    fx, fy = float(intrinsic.get_focal_length()[0]), \
        float(intrinsic.get_focal_length()[1])
    cx, cy = float(intrinsic.get_principal_point()[0]), \
        float(intrinsic.get_principal_point()[1])
    height, width = depth_array.shape
    u, v = np.meshgrid(np.arange(width, dtype=np.float32),
                       np.arange(height, dtype=np.float32))
    z = depth_array
    valid = z > 0
    points_cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
    points_cam_flat = points_cam[valid]
    points_map = points_cam_flat @ map_to_camera[:3, :3].T + \
        map_to_camera[:3, 3]
    keep = in_region(points_map[:, 0], points_map[:, 1], points_map[:, 2])
    masked = depth_array.copy()
    masked_flat = masked[valid]
    masked_flat[~keep] = 0.0
    masked[valid] = masked_flat
    return masked, int(keep.sum()), int(valid.sum())


def integrate_volume(entries, intrinsic, depth_trunc, voxel_m,
                     in_region=None):
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_m,
        sdf_trunc=sdf_trunc_for(voxel_m),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    total_kept = 0
    total_valid = 0
    for index, (rgb, depth_array, map_to_camera) in enumerate(entries):
        if in_region is not None:
            depth_array, kept, valid = _depth_mask_in_region(
                depth_array, intrinsic, map_to_camera, in_region)
            total_kept += kept
            total_valid += valid
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(depth_array),
            depth_scale=1.0,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, np.linalg.inv(map_to_camera))
    if in_region is not None and total_valid:
        print(f"region_pixels_kept={total_kept}/{total_valid}", flush=True)
    print(f"tsdf_memory_current_bytes={stage_memory_bytes()}", flush=True)
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return mesh


def crop_to_polygon_bbox(mesh, polygon, margin_m=CONTEXT_MARGIN_M):
    vertices = np.asarray(mesh.vertices)
    polygon = np.asarray(polygon)
    low = polygon.min(axis=0)[:2] - margin_m
    high = polygon.max(axis=0)[:2] + margin_m
    keep = np.all((vertices[:, :2] >= low) & (vertices[:, :2] <= high), axis=1)
    cropped = subset_mesh(mesh, keep)
    print(f"context_crop=low={low.tolist()} high={high.tolist()} "
          f"triangles={len(cropped.triangles)}/{len(mesh.triangles)}")
    return cropped


def crop_to_cylinder(mesh, center_xy, radius_m=DETAIL_RADIUS_M):
    vertices = np.asarray(mesh.vertices)
    radial = np.hypot(vertices[:, 0] - center_xy[0],
                      vertices[:, 1] - center_xy[1])
    cropped = subset_mesh(mesh, radial <= radius_m)
    print(f"detail_crop=center={list(center_xy)} radius={radius_m} "
          f"triangles={len(cropped.triangles)}/{len(mesh.triangles)}")
    return cropped


def _refine_center(poi, polygon):
    """Centre de raffinement : POI cliqué si présent, sinon centre du polygone.

    V4.1 fix: the UI writes poi_xy_m: [] when no POI was clicked; indexing
    an empty list crashed the whole reconstruction (IndexError observed
    2026-11-28, failed_zone_20261128_101224).
    """
    if poi is not None and len(poi) >= 2:
        return (float(poi[0]), float(poi[1]))
    return tuple(float(v) for v in polygon.mean(axis=0))


def resolve_detail_poi(poi, detail_center):
    """POI used for the 3 mm detail volume (V5.3 contract).

    An explicit --detail-center (relaunch of a run recorded without a POI)
    wins; otherwise the recorded zone-file poi_xy_m. Both absent -> None
    (no detail volume; never placed silently).

    Contract:
    - canonical representation: [x, y] floats in the MAP frame, meters;
    - a value that is present but invalid (wrong arity, non-finite) raises
      ValueError — an unusable POI must fail loudly instead of silently
      degrading to a context-only reconstruction;
    - empty/None -> None (explicit "detail scan not configured" state,
      reported in the manifest as detail_center_source="none").
    """
    if detail_center is not None:
        return _validated_poi(detail_center, "--detail-center")
    if poi is not None and len(poi) >= 2:
        return _validated_poi(poi, "zone_file poi_xy_m")
    return None


def _validated_poi(values, source):
    try:
        x, y = float(values[0]), float(values[1])
    except (TypeError, ValueError, IndexError) as error:
        raise ValueError(f"invalid detail POI from {source}: "
                         f"{values!r} ({error})") from error
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"invalid detail POI from {source}: "
                         f"non-finite coordinates ({x}, {y})")
    return [x, y]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag_path")
    parser.add_argument("--zone-file", required=True,
                        help="YAML with polygon (map, 4+ xy corners) and "
                             "optional poi_xy_m")
    parser.add_argument("--config", default=f"{G1_SCANNER_ROOT}/config/recon.yaml")
    parser.add_argument("--gt", default=None,
                        help="scene ground truth YAML for zone metrics")
    parser.add_argument("--source", default="trial",
                        help="who launched this reconstruction (trial or "
                             "ui_session), recorded in the result manifest")
    parser.add_argument("--detail-center", nargs=2, type=float, default=None,
                        metavar=("X", "Y"),
                        help="explicit POI (map, meters) for the 3 mm detail "
                             "volume, for relaunching a zone reconstruction "
                             "whose recorded zone file has no poi_xy_m. "
                             "Explicit operator decision: the detail volume "
                             "is never placed silently.")
    args = parser.parse_args()

    zone = yaml.safe_load(Path(args.zone_file).read_text())
    polygon = np.asarray(zone["polygon_xy_m"], dtype=np.float64)
    poi = zone.get("poi_xy_m")
    refine_center = _refine_center(poi, polygon)
    # V5.2: an explicit --detail-center (relaunch of an old run recorded
    # without a POI) enables the 3 mm detail volume; the recorded zone file
    # stays untouched.
    detail_poi = resolve_detail_poi(poi, args.detail_center)

    entries, intrinsic, depth_trunc = gather_keyframes(
        args.bag_path, args.config, refine_center=refine_center)
    cfg = yaml.safe_load(Path(args.config).read_text())
    print(f"zone_keyframes={len(entries)}", flush=True)

    polygon = np.asarray(polygon, dtype=np.float64)
    low = polygon.min(axis=0) - CONTEXT_MARGIN_M
    high = polygon.max(axis=0) + CONTEXT_MARGIN_M

    def in_context(x, y, z):
        return (x >= low[0]) & (x <= high[0]) & \
               (y >= low[1]) & (y <= high[1])

    context = integrate_volume(entries, intrinsic, depth_trunc,
                               CONTEXT_VOXEL_M, in_region=in_context)
    raw_context = context  # V2: pre-crop, for geometry/mesh_raw.ply
    context = crop_to_polygon_bbox(context, polygon)
    detail = None
    if detail_poi:
        poi_xy = (float(detail_poi[0]), float(detail_poi[1]))

        def in_detail(x, y, z):
            return (np.hypot(x - poi_xy[0], y - poi_xy[1]) <=
                    DETAIL_RADIUS_M) & (z <= 2.5)

        detail = integrate_volume(entries, intrinsic, depth_trunc,
                                  DETAIL_VOXEL_M, in_region=in_detail)
        detail = crop_to_cylinder(detail, poi_xy)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"{G1_SCANNER_ROOT}/data/reconstructions") / \
        f"zone_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    context_path = output_dir / "zone_context.ply"
    o3d.io.write_triangle_mesh(str(context_path), context)
    print(f"context_ply={context_path}")
    detail_path = None
    if detail is not None and len(detail.triangles) > 0:
        detail_path = output_dir / "zone_detail.ply"
        o3d.io.write_triangle_mesh(str(detail_path), detail)
        print(f"detail_ply={detail_path}")

    # V5.3 LOT E: explicit GT-free quality status, computed from the
    # keyframes before they are released. success=True only means the
    # TSDF integration completed; the quality block tells the operator
    # what the detail volume is actually worth.
    from g1_recon.recon_quality import CONTEXT_ONLY, detail_quality
    if detail_poi:
        quality = detail_quality(entries, intrinsic,
                                 (float(detail_poi[0]), float(detail_poi[1])))
    else:
        quality = {
            "status": CONTEXT_ONLY,
            "reasons": ["no valid detail POI: detail volume not built, "
                        "object quality not assessable"],
            "object_frames": 0,
            "azimuthal_coverage": None,
            "multiview_reprojection": None,
        }
    print("recon_quality=" + json.dumps(
        {"status": quality["status"], "reasons": quality["reasons"],
         "object_frames": quality["object_frames"]}), flush=True)

    # V2 organized delivery folder. Texture baking is skipped for zone
    # runs (whole-zone mesh, far above the texture baker budget): the
    # skip is reported honestly in texture/texture_metrics.json.
    from g1_recon.v2_exports import v2_exports
    v2_exports(output_dir, raw_context, context, entries, intrinsic,
               cfg, clean_filename="zone_context.ply", bake_texture=False)
    del entries

    # EXPORT-FIX P0: manifest for the UI download button. Primary = the
    # whole-zone context volume; the POI detail volume is an extra.
    from g1_recon.recon_result import write_result
    write_result(output_dir, "zone", primary_path=context_path,
                 extras=[detail_path] if detail_path else [],
                 success=True, source=args.source,
                 meta={
                     "bag": str(args.bag_path),
                     "detail_center_xy_m": (list(map(float, detail_poi))
                                            if detail_poi else []),
                     "detail_center_source":
                         ("cli" if args.detail_center
                          else ("zone_file" if poi else "none")),
                     "quality": quality,
                 },
                 artifacts={
                     "geometry_raw": "geometry/mesh_raw.ply",
                     "geometry_clean": "geometry/mesh_clean.ply",
                     "geometry_metrics": "geometry/mesh_metrics.json",
                     "vertex_color": "color/mesh_vertex_color.ply",
                     "color_metrics": "color/color_metrics.json",
                     "texture_metrics": "texture/texture_metrics.json",
                     "camera_intrinsics": "metadata/camera_intrinsics.json",
                     "poses": "metadata/poses.json",
                 })

    peak = cgroup_peak_memory_bytes()
    print(f"cgroup_memory_peak_bytes={peak}")

    if args.gt:
        from g1_recon.zone_metrics import evaluate_zone
        metrics = evaluate_zone(context, args.gt)
        print("zone_metrics=" + json.dumps(metrics["surface"] if
                                           "surface" in metrics else {
            "p95_surface_mm": metrics["p95_surface_mm"],
            "median_surface_mm": metrics["median_surface_mm"],
            "completeness_15mm": metrics["completeness_15mm"],
        }))
        print("zone_reference_errors=" +
              json.dumps(metrics["reference_errors"]))
        with open(output_dir / "zone_metrics.yaml", "w") as stream:
            yaml.safe_dump(metrics, stream)
    return 0


if __name__ == "__main__":
    sys.exit(main())
