"""Isolated colored-ICP worker (Mission 7).

Open3D 0.17's colored ICP segfaults natively on some inputs (reproduced on
synthetic clouds; mission-6 real-bag runs survived but the crash risk in the
main reconstruction process is unacceptable). This worker runs ONE colored
ICP cascade in its own process: a native crash then costs nothing but a
non-zero exit code and the caller falls back to the deterministic
point-to-point cascade.

Protocol: worker receives argv[1] = path to a .npz with ps, cs, pt, ct
(points and colors of source/target, colors may be absent), argv[2] = JSON
list of (max_correspondence_distance_m, voxel_size_m) stages and argv[3] =
JSON 4x4 initial transformation. On success prints one JSON line
{"transformation": [[...]]}. Any problem exits non-zero (RuntimeError,
segfault, timeout handled by the caller).
"""
import json
import sys

import numpy as np
import open3d as o3d


def main():
    data = np.load(sys.argv[1])
    cascade = tuple(
        (float(max_corr), float(voxel))
        for max_corr, voxel in json.loads(sys.argv[2])
    )
    initial = np.asarray(json.loads(sys.argv[3]), dtype=np.float64)

    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(data["ps"])
    if "cs" in data.files:
        source.colors = o3d.utility.Vector3dVector(data["cs"])
    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(data["pt"])
    if "ct" in data.files:
        target.colors = o3d.utility.Vector3dVector(data["ct"])

    estimator = o3d.pipelines.registration.TransformationEstimationForColoredICP()
    transformation = initial
    for max_corr, voxel in cascade:
        coarse = source.voxel_down_sample(voxel)
        target_coarse = target.voxel_down_sample(voxel)
        for cloud in (coarse, target_coarse):
            cloud.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(
                    radius=3.0 * voxel, max_nn=30
                )
            )
        result = o3d.pipelines.registration.registration_icp(
            coarse, target_coarse, max_corr, transformation, estimator,
            o3d.pipelines.registration.ICPConvergenceCriteria(
                relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=60
            ),
        )
        transformation = result.transformation
        if not np.all(np.isfinite(transformation)):
            sys.exit(3)
    print(json.dumps({"transformation": transformation.tolist()}))


if __name__ == "__main__":
    main()
