import sys
import numpy as np
import open3d as o3d


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 inspect_pointcloud.py <path_to_file.ply>")
        sys.exit(1)

    pcd = o3d.io.read_point_cloud(sys.argv[1])
    pts = np.asarray(pcd.points)
    print(f"Points      : {len(pts)}")
    print(f"Has normals : {pcd.has_normals()}")
    if len(pts) > 0:
        print(f"Min (m)     : {pts.min(axis=0).round(3)}")
        print(f"Max (m)     : {pts.max(axis=0).round(3)}")
        print(f"Extent (m)  : {(pts.max(axis=0) - pts.min(axis=0)).round(3)}")

    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=[0, 0, 0])
    o3d.visualization.draw_geometries([pcd, coord_frame])


if __name__ == '__main__':
    main()