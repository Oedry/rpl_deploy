"""Multi-view UV texture baking (G1 SCAN V2, Phase 4).

Builds mesh_textured.obj + .mtl + texture.png from the CLEANED mesh (the
geometry is NEVER modified: same vertices/triangles, only UVs are added)
and the scan's RGB views.

Method (no new dependency: numpy + PIL only):
1. Shelf-pack one square tile per triangle in a power-of-two atlas.
2. Pick, per triangle, the best view by score = cos(incidence) weighted by
   closeness, with REAL visibility: ray from camera to triangle centroid
   against the mesh itself (RaycastingScene) must not hit anything closer
   than the centroid (occlusion).
3. Rasterize the tile in barycentric coordinates; for each texel, project
   the 3-D point into the chosen view and sample RGB; invalid samples
   (pixel rejected by the view's depth consistency) fall back to the next
   best views; texels never observed stay black and are counted.
4. Optional bounded exposure equalization: per-view median gain computed on
   triangles observed by several views, clipped to +/-25 %.

Limitations (Open3D 0.17 has no UV parameterization; a full conformal
atlas like xatlas would need a new dependency, refused here):
- one square tile per triangle (no triangle merging in chart space): the
  texture uses more space than a true parameterization, seams between
  tiles are unsmoothed;
- per-triangle tiles avoid any stretching (no chart boundary distortion).
"""
import numpy as np
from PIL import Image

try:  # occlusion + projection helpers
    import open3d as o3d
except ImportError:  # pragma: no cover
    o3d = None

from pathlib import Path

TILE_PX = 16
ATLAS_MAX = 4096
TEXELS_PER_TRIANGLE = TILE_PX * TILE_PX
OCCLUSION_TOLERANCE_M = 0.01
DEPTH_CONSISTENCY_M = 0.02
GAIN_CLIP = 0.25
MAX_TRIANGLES = 100_000  # zone-context meshes: texture skipped, not faked


def _project(points_map, map_to_camera, intrinsic):
    """Pixel coordinates + axis depth of map points in one view.

    The 4x4 is the TF-derived camera pose matrix M. Measured empirically
    on the G0 bag (2026-11-27): the projection consistent with the depth
    images for ALL views is p_cam = R^T (p_map - t), i.e. in row-vector
    numpy: (p_map - t) @ R, and the camera position in map is t. (Open3D
    TSDF uses extrinsic = inv(M) with the same convention.)
    """
    relative = points_map - map_to_camera[:3, 3]
    points_cam = relative @ map_to_camera[:3, :3]
    z = points_cam[:, 2]
    valid = z > 0.01
    us = intrinsic[0, 0] * points_cam[:, 0] / np.where(valid, z, 1.0) \
        + intrinsic[0, 2]
    vs = intrinsic[1, 1] * points_cam[:, 1] / np.where(valid, z, 1.0) \
        + intrinsic[1, 2]
    return np.stack([us, vs], axis=1), z, valid


def view_scores(mesh, entries, intrinsic):
    """Per-triangle per-view visibility scores (occlusion-aware)."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    centroids = vertices[triangles].mean(axis=1)
    normals = np.asarray(mesh.triangle_normals)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    scores = np.full((len(triangles), len(entries)), -1.0)
    for view_index, (_, _, map_to_camera) in enumerate(entries):
        camera = map_to_camera[:3, 3]
        direction = camera - centroids
        distance = np.linalg.norm(direction, axis=1)
        direction = direction / np.maximum(distance[:, None], 1e-9)
        incidence = (normals * direction).sum(axis=1)
        # occlusion: closest mesh hit from the centroid toward the camera.
        # (Open3D 0.17 cast_rays takes a single (N, 6) rays tensor; the
        # origin is offset toward the camera so the triangle does not
        # ray-cast against itself.)
        origins = centroids + direction * OCCLUSION_TOLERANCE_M
        rays = np.concatenate(
            [origins, direction], axis=1).astype(np.float32)
        result = scene.cast_rays(o3d.core.Tensor(rays))
        hit_distance = result["t_hit"].numpy()
        visible = (
            (incidence > 0.0)
            & (distance < 2.0)
            & (~np.isfinite(hit_distance)
               | (hit_distance >=
                  distance - 2.0 * OCCLUSION_TOLERANCE_M))
        )
        scores[visible, view_index] = (
            incidence[visible] / (1.0 + 0.5 * distance[visible]))
    return scores, centroids


def equalize_exposure(entries, mesh, scores, centroids, intrinsic):
    """Bounded per-view gain matching (median on shared triangles)."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    visible = scores > 0
    per_view_count = visible.sum(axis=1)
    shared = per_view_count >= 2
    if int(shared.sum()) < 50:
        return entries, None
    ref_medians = []
    for view_index, (rgb, _, map_to_camera) in enumerate(entries):
        tri_index = np.nonzero(shared & visible[:, view_index])[0]
        if len(tri_index) < 20:
            ref_medians.append(None)
            continue
        pix, z, ok = _project(centroids[tri_index], map_to_camera, intrinsic)
        ok &= (pix[:, 0] >= 0) & (pix[:, 0] < rgb.shape[1]) \
            & (pix[:, 1] >= 0) & (pix[:, 1] < rgb.shape[0])
        if int(ok.sum()) < 20:
            ref_medians.append(None)
            continue
        samples = rgb[pix[ok, 1].astype(int), pix[ok, 0].astype(int)]
        ref_medians.append(np.median(samples, axis=0))
    valid = [m for m in ref_medians if m is not None]
    if len(valid) < 2:
        return entries, None
    target = np.median(np.stack(valid), axis=0)
    gains = []
    entries_out = []
    for view_index, (rgb, depth, map_to_camera) in enumerate(entries):
        median = ref_medians[view_index]
        if median is None:
            entries_out.append((rgb, depth, map_to_camera))
            gains.append(1.0)
            continue
        gain = np.clip(target / np.maximum(median, 1e-3), 1.0 - GAIN_CLIP,
                       1.0 + GAIN_CLIP)
        balanced = np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(
            np.uint8)
        entries_out.append((balanced, depth, map_to_camera))
        gains.append([round(float(g), 4) for g in gain])
    return entries_out, {"gain_per_view": gains, "method":
                         "median-on-shared-triangles, clip +/-25 %"}


def bake(mesh, entries, intrinsic, obj_path, mtl_path, png_path,
         name="mesh_textured"):
    """Bake a multi-view texture; returns metrics or None (skipped)."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if len(triangles) == 0:
        return None
    if len(triangles) > MAX_TRIANGLES:
        return {"skipped": True, "reason":
                f"{len(triangles)} triangles > {MAX_TRIANGLES}: texture "
                "non produite (trop dense), maillage non modifié"}
    k = np.asarray(intrinsic, dtype=np.float64)
    scores, centroids = view_scores(mesh, entries, k)
    if not (scores > 0).any():
        return None
    entries, gain_report = equalize_exposure(
        entries, mesh, scores, centroids, k)
    best_view = np.argmax(scores, axis=1)
    view_order = np.argsort(-scores, axis=1)

    # ---- shelf packing ------------------------------------------------
    n = len(triangles)
    per_row = ATLAS_MAX // (TILE_PX + 2)  # 2 px gutter
    tile_u = (np.arange(n) % per_row) * (TILE_PX + 2) + 1
    tile_v = (np.arange(n) // per_row) * (TILE_PX + 2) + 1
    rows_used = (n // per_row) + 1
    if rows_used * (TILE_PX + 2) > ATLAS_MAX:
        return {"skipped": True, "reason": "atlas overflow"}
    texture = np.zeros((ATLAS_MAX, ATLAS_MAX, 3), dtype=np.uint8)
    painted = np.zeros(n, dtype=bool)
    texel_valid = np.zeros(n * TILE_PX * TILE_PX, dtype=bool)

    tri_verts = vertices[triangles]  # n x 3 x 3
    tile_2d = np.stack([
        np.stack([tile_u, tile_v + TILE_PX], axis=1),      # corner A
        np.stack([tile_u + TILE_PX, tile_v + TILE_PX], axis=1),  # corner B
        np.stack([tile_u, tile_v], axis=1),                # corner C
    ], axis=1).astype(np.float64)  # n x 3 x 2

    bary = _texel_barycentric(TILE_PX)  # (TILE_PX*TILE_PX) x 3
    for tri_index in range(n):
        view_index = int(best_view[tri_index])
        if scores[tri_index, view_index] <= 0:
            continue
        texel_points = bary @ tri_verts[tri_index]  # (t) x 3
        rgb, _, map_to_camera = entries[view_index]
        pix, z, ok = _project(texel_points, map_to_camera, k)
        ok &= (pix[:, 0] >= 0) & (pix[:, 0] < rgb.shape[1]) \
            & (pix[:, 1] >= 0) & (pix[:, 1] < rgb.shape[0])
        # depth consistency: the view must actually see this surface
        if ok.any():
            depth = entries[view_index][1]
            pi = pix[ok].astype(int)
            ok[ok] = np.abs(depth[pi[:, 1], pi[:, 0]] - z[ok]) \
                <= DEPTH_CONSISTENCY_M
        if not ok.any():
            # try fallback views
            for fallback in view_order[tri_index][1:]:
                if scores[tri_index, fallback] <= 0:
                    break
                rgb, _, map_to_camera = entries[int(fallback)]
                pix, z, ok = _project(texel_points, map_to_camera, k)
                ok &= (pix[:, 0] >= 0) & (pix[:, 0] < rgb.shape[1]) \
                    & (pix[:, 1] >= 0) & (pix[:, 1] < rgb.shape[0])
                if ok.any():
                    depth = entries[int(fallback)][1]
                    pi = pix[ok].astype(int)
                    ok[ok] = np.abs(depth[pi[:, 1], pi[:, 0]] - z[ok]) \
                        <= DEPTH_CONSISTENCY_M
                if ok.any():
                    break
            if not ok.any():
                continue
        colors = rgb[pix[ok, 1].astype(int), pix[ok, 0].astype(int)]
        texels = np.nonzero(ok)[0]
        base = tri_index * TILE_PX * TILE_PX
        texel_valid[base + texels] = True
        tu = tile_u[tri_index] + (texels % TILE_PX)
        tv = tile_v[tri_index] + (texels // TILE_PX)
        texture[tv, tu] = colors
        painted[tri_index] = True

    # fill unpainted texels of painted triangles from painted neighbors
    _dilate_holes(texture, texel_valid, n, tile_u, tile_v)

    Image.fromarray(texture).save(png_path)
    _write_obj(obj_path, mtl_path, Path(png_path).name, vertices, triangles,
               tile_2d, name)

    base = np.arange(n) * TILE_PX * TILE_PX
    per_triangle_valid = texel_valid.reshape(n, -1).mean(axis=1)
    observed = per_triangle_valid[painted]
    return {
        "skipped": False,
        "triangles_total": int(n),
        "triangles_painted": int(painted.sum()),
        "painted_ratio": round(float(painted.mean()), 4),
        "texels_valid_ratio_on_painted": round(
            float(observed.mean()), 4) if len(observed) else 0.0,
        "texels_unobserved_ratio": round(
            float(1 - observed.mean()), 4) if len(observed) else 1.0,
        "tile_px": TILE_PX,
        "atlas_px": ATLAS_MAX,
        "exposure": gain_report,
    }


def _texel_barycentric(tile_px):
    xs = (np.arange(tile_px) + 0.5) / tile_px
    ys = (np.arange(tile_px) + 0.5) / tile_px
    grid_u, grid_v = np.meshgrid(xs, ys)
    u = grid_u.reshape(-1)
    # corners: A=(0,1) B=(1,1) bottom edge, C=(0,0) top-left (image coords,
    # y down); texel row r -> y_img in [0,1] from C towards A/B
    w = 1.0 - grid_v.reshape(-1)  # alpha_C
    return np.stack([1.0 - u - w, u, w], axis=1)


def _dilate_holes(texture, texel_valid, n, tile_u, tile_v):
    """Fill black texels inside painted tiles with the tile's mean color."""
    per_triangle = texel_valid.reshape(n, TILE_PX, TILE_PX)
    for tri_index in range(n):
        tile = texture[tile_v[tri_index]:tile_v[tri_index] + TILE_PX,
                       tile_u[tri_index]:tile_u[tri_index] + TILE_PX]
        if tile.shape[0] < TILE_PX or tile.shape[1] < TILE_PX:
            continue
        mask = per_triangle[tri_index]
        if mask.all() or not mask.any():
            continue
        tile[~mask] = tile[mask].mean(axis=0)


def _write_obj(obj_path, mtl_path, png_name, vertices, triangles, tile_2d,
               name):
    with open(obj_path, "w") as obj, open(mtl_path, "w") as mtl:
        mtl.write(f"newmtl {name}\nKd 1.0 1.0 1.0\nmap_Kd {png_name}\n")
        obj.write(f"mtllib {Path(mtl_path).name}\n")
        obj.write(f"usemtl {name}\n")
        for vertex in vertices:
            obj.write(f"v {vertex[0]:.6f} {vertex[1]:.6f} "
                      f"{vertex[2]:.6f}\n")
        for uv in tile_2d.reshape(-1, 2):
            obj.write(f"vt {uv[0] / ATLAS_MAX:.6f} "
                      f"{1.0 - uv[1] / ATLAS_MAX:.6f}\n")
        for index, triangle in enumerate(triangles):
            base = index * 3
            obj.write(
                f"f {triangle[0] + 1}/{base + 1} "
                f"{triangle[1] + 1}/{base + 2} "
                f"{triangle[2] + 1}/{base + 3}\n")
