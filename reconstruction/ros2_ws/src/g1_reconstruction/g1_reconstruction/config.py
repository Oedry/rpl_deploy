import yaml
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


def load_yaml_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def pointcloud2_to_xyz_array(msg: PointCloud2) -> np.ndarray:
    """Convertit un sensor_msgs/PointCloud2 en tableau NumPy (N, 3) float32."""
    if msg.width * msg.height == 0:
        return np.empty((0, 3), dtype=np.float32)

    field_names = [f.name for f in msg.fields]
    if not all(k in field_names for k in ('x', 'y', 'z')):
        return np.empty((0, 3), dtype=np.float32)

    dtype_list = []
    offset = 0
    for field in sorted(msg.fields, key=lambda f: f.offset):
        if field.offset > offset:
            dtype_list.append((f'_pad_{offset}', np.uint8, field.offset - offset))
        np_type = {
            PointField.INT8: np.int8,
            PointField.UINT8: np.uint8,
            PointField.INT16: np.int16,
            PointField.UINT16: np.uint16,
            PointField.INT32: np.int32,
            PointField.UINT32: np.uint32,
            PointField.FLOAT32: np.float32,
            PointField.FLOAT64: np.float64,
        }.get(field.datatype, np.float32)
        dtype_list.append((field.name, np_type))
        offset = field.offset + np.dtype(np_type).itemsize * field.count

    if msg.point_step > offset:
        dtype_list.append((f'_pad_end', np.uint8, msg.point_step - offset))

    cloud_arr = np.frombuffer(msg.data, dtype=np.dtype(dtype_list))
    xyz = np.column_stack((cloud_arr['x'], cloud_arr['y'], cloud_arr['z'])).astype(np.float32)
    valid_mask = np.isfinite(xyz).all(axis=1)
    return xyz[valid_mask]


def xyz_array_to_pointcloud2(points: np.ndarray, frame_id: str, stamp) -> PointCloud2:
    """Convertit un tableau NumPy (N, 3) float32 en sensor_msgs/PointCloud2."""
    msg = PointCloud2()
    msg.header = Header(frame_id=frame_id, stamp=stamp)
    pts = np.asarray(points, dtype=np.float32)

    msg.height = 1
    msg.width = pts.shape[0]
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * pts.shape[0]
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg