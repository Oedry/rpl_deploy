import os
import sys
import time

for _ros_path in (
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/site-packages",
):
    if os.path.isdir(_ros_path) and _ros_path not in sys.path:
        sys.path.append(_ros_path)
import leap
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray, PoseStamped


def rotate_vec_by_inv_quat(vx, vy, vz, qx, qy, qz, qw):
    """Projette le vecteur (vx, vy, vz) dans le repère local défini par le quaternion (qx, qy, qz, qw)."""
    ux, uy, uz = -qx, -qy, -qz
    # t = 2 * cross(u, v)
    tx = 2.0 * (uy * vz - uz * vy)
    ty = 2.0 * (uz * vx - ux * vz)
    tz = 2.0 * (ux * vy - uy * vx)
    # v' = v + qw * t + cross(u, t)
    rx = vx + qw * tx + (uy * tz - uz * ty)
    ry = vy + qw * ty + (uz * tx - ux * tz)
    rz = vz + qw * tz + (ux * ty - uy * tx)
    return rx, ry, rz


class LeapRosPublisher(Node, leap.Listener):
    def __init__(self, conn):
        Node.__init__(self, "leap_motion_publisher")
        leap.Listener.__init__(self)
        self.conn = conn

        self.pubs = {
            "left": {
                "wrist": self.create_publisher(PoseStamped, "/leap_motion/left/wrist_pose", 10),
                "fingers": self.create_publisher(PoseArray, "/leap_motion/left/fingers", 10),
            },
            "right": {
                "wrist": self.create_publisher(PoseStamped, "/leap_motion/right/wrist_pose", 10),
                "fingers": self.create_publisher(PoseArray, "/leap_motion/right/fingers", 10),
            },
        }

        self.latest_hands = (0.0, None, {"left": None, "right": None})
        self.logged_first_frame = False
        self.timer = self.create_timer(0.01, self.publish_cb)

    def on_connection_event(self, event):
        self.get_logger().info("Connexion établie avec leapd.")
        self.conn.set_tracking_mode(leap.TrackingMode.Desktop)

    def on_device_event(self, event):
        self.get_logger().info("Capteur Leap Motion détecté.")

    def on_tracking_event(self, event):
        try:
            snapshot = {"left": None, "right": None}
            for hand in event.hands:
                side = "left" if hand.type == leap.HandType.Left else "right"

                # Position du poignet (mm -> m) et orientation de la main
                wp = hand.arm.next_joint
                wq = hand.palm.orientation
                wx, wy, wz = wp.x * 0.001, wp.y * 0.001, wp.z * 0.001
                qwx, qwy, qwz, qww = float(wq.x), float(wq.y), float(wq.z), float(wq.w)

                # Positions des 5 bouts de doigts (phalange distale) dans le repère local du poignet
                fingers_data = []
                for idx in range(5):
                    distal = hand.digits[idx].bones[3]
                    tip = distal.next_joint
                    fq = distal.rotation
                    dx = tip.x * 0.001 - wx
                    dy = tip.y * 0.001 - wy
                    dz = tip.z * 0.001 - wz
                    lx, ly, lz = rotate_vec_by_inv_quat(dx, dy, dz, qwx, qwy, qwz, qww)
                    fingers_data.append(
                        (lx, ly, lz, float(fq.x), float(fq.y), float(fq.z), float(fq.w))
                    )

                snapshot[side] = {
                    "wrist": (wx, wy, wz, qwx, qwy, qwz, qww),
                    "fingers": fingers_data,
                }

            self.latest_hands = (time.monotonic(), self.get_clock().now().to_msg(), snapshot)
            if not self.logged_first_frame and (snapshot["left"] or snapshot["right"]):
                self.get_logger().info("Flux poignet + 5 doigts actif sur /leap_motion/*.")
                self.logged_first_frame = True
        except Exception as e:
            self.get_logger().error(f"Erreur dans on_tracking_event : {e}")

    def publish_cb(self):
        received, now, snapshot = self.latest_hands
        if now is None or time.monotonic() - received > 0.15:
            return

        for side in ("left", "right"):
            hand_data = snapshot[side]
            if hand_data is None:
                continue

            wx, wy, wz, qwx, qwy, qwz, qww = hand_data["wrist"]
            wrist_msg = PoseStamped()
            wrist_msg.header.stamp = now
            wrist_msg.header.frame_id = "leap_motion"
            wrist_msg.pose.position.x = wx
            wrist_msg.pose.position.y = wy
            wrist_msg.pose.position.z = wz
            wrist_msg.pose.orientation.x = qwx
            wrist_msg.pose.orientation.y = qwy
            wrist_msg.pose.orientation.z = qwz
            wrist_msg.pose.orientation.w = qww
            self.pubs[side]["wrist"].publish(wrist_msg)

            fingers_msg = PoseArray()
            fingers_msg.header.stamp = now
            fingers_msg.header.frame_id = f"leap_{side}_wrist"
            for lx, ly, lz, fqx, fqy, fqz, fqw in hand_data["fingers"]:
                p = Pose()
                p.position.x = lx
                p.position.y = ly
                p.position.z = lz
                p.orientation.x = fqx
                p.orientation.y = fqy
                p.orientation.z = fqz
                p.orientation.w = fqw
                fingers_msg.poses.append(p)
            self.pubs[side]["fingers"].publish(fingers_msg)


def main():
    rclpy.init()
    conn = leap.Connection()
    node = LeapRosPublisher(conn)
    conn.add_listener(node)

    with conn.open():
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
