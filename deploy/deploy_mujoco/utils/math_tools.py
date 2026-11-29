import math
import numpy as np


def get_gravity_orientation(quaternion: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quaternion[0], quaternion[1], quaternion[2], quaternion[3]
    grav = np.zeros(3, dtype=np.float32)
    grav[0] = 2.0 * (-qz * qx + qw * qy)
    grav[1] = -2.0 * (qz * qy + qw * qx)
    grav[2] = 1.0 - 2.0 * (qw * qw + qz * qz)
    return grav


def pd_control(
    target_q: np.ndarray,
    q: np.ndarray,
    kp: np.ndarray,
    target_dq: np.ndarray,
    dq: np.ndarray,
    kd: np.ndarray,
) -> np.ndarray:
    return (target_q - q) * kp + (target_dq - dq) * kd


def shape_axis(v: float, deadzone: float = 0.15) -> float:
    """Zone morte + renormalisation linéaire."""
    v = float(np.clip(v, -1.0, 1.0))
    if abs(v) < deadzone:
        return 0.0
    return (v - np.sign(v) * deadzone) / (1.0 - deadzone)


def slew_toward(cmd: np.ndarray, target: np.ndarray, rate: np.ndarray, dt: float) -> np.ndarray:
    """Rampe de vitesse bornée par axe (évite les à-coups d'arrêt)."""
    delta = np.clip(target - cmd, -rate * dt, rate * dt)
    return cmd + delta


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_leap_axes(q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    qx, qy, qz, qw = q.x, q.y, q.z, q.w
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        return (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 0.0, -1.0]),
        )
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm

    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r10 = 2.0 * (qx * qy + qz * qw)
    r20 = 2.0 * (qx * qz - qy * qw)

    r01 = 2.0 * (qx * qy - qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r21 = 2.0 * (qy * qz + qx * qw)

    r02 = 2.0 * (qx * qz + qy * qw)
    r12 = 2.0 * (qy * qz - qx * qw)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    x_axis = np.array([r00, r10, r20], dtype=float)
    palm_out = np.array([-r01, -r11, -r21], dtype=float)
    forward = np.array([-r02, -r12, -r22], dtype=float)
    return x_axis, palm_out, forward


def quat_to_robot_hand_matrix(q, side: str) -> np.ndarray:
    _, palm_leap, finger_leap = quat_to_leap_axes(q)

    x_rob = np.array([-finger_leap[2], -finger_leap[0], finger_leap[1]], dtype=float)
    nx = np.linalg.norm(x_rob)
    if nx < 1e-6:
        return np.eye(3)
    x_rob /= nx

    palm_rob = np.array([-palm_leap[2], -palm_leap[0], palm_leap[1]], dtype=float)
    y_raw = -palm_rob if side == "left" else palm_rob

    y_rob = y_raw - np.dot(y_raw, x_rob) * x_rob
    ny = np.linalg.norm(y_rob)
    if ny < 1e-6:
        return np.eye(3)
    y_rob /= ny
    z_rob = np.cross(x_rob, y_rob)

    return np.column_stack((x_rob, y_rob, z_rob))


def matrix_to_xyz_euler(
    R: np.ndarray,
    roll_gain: float = 1.05,
    pitch_gain: float = 1.0,
    yaw_gain: float = 1.0,
) -> tuple[float, float, float]:
    sin_pitch = float(np.clip(R[0, 2], -1.0, 1.0))
    pitch = math.asin(sin_pitch)
    roll = math.atan2(-R[1, 2], R[2, 2])
    yaw = math.atan2(-R[0, 1], R[0, 0])
    return (
        roll * roll_gain,
        pitch * pitch_gain,
        yaw * yaw_gain,
    )