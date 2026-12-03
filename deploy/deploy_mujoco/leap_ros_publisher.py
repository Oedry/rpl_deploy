"""Publieur ROS 2 du Leap Motion (PC capteur) : /leap_motion/{left,right}/{wrist_pose,fingers}.

Ne publie que les trames NOUVELLES, horodatées à leur capture : une main qui sort du champ, ou un capteur
débranché, cesse d'être publié, et l'abonné la voit perdue au bout de son délai de fraîcheur.

Contrat :
- wrist_pose (PoseStamped, frame `leap_motion`) : position du poignet (m) et orientation de la paume,
  repère capteur ;
- fingers (PoseArray, frame `leap_<cote>_wrist`) : 5 bouts de doigts (pouce en 0) dans le repère du
  poignet, orientations distales dans le repère capteur.
L'écartement pouce-doigts est calculé par l'abonné (`g1d_mains.mapping.ecart_pouce_doigts`), à un seul
endroit.

Lancer avec l'environnement ROS 2 sourcé (`source /opt/ros/<distro>/setup.bash`) et ROS_DOMAIN_ID=42.
"""

from __future__ import annotations

import contextlib
import threading
import traceback

import leap
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from rclpy.node import Node


def rotate_vec_by_inv_quat(vx, vy, vz, qx, qy, qz, qw):
    """Projette le vecteur (vx, vy, vz) dans le repère local défini par le quaternion (qx, qy, qz, qw)."""
    ux, uy, uz = -qx, -qy, -qz
    tx = 2.0 * (uy * vz - uz * vy)
    ty = 2.0 * (uz * vx - ux * vz)
    tz = 2.0 * (ux * vy - uy * vx)
    rx = vx + qw * tx + (uy * tz - uz * ty)
    ry = vy + qw * ty + (uz * tx - ux * tz)
    rz = vz + qw * tz + (ux * ty - uy * tx)
    return rx, ry, rz


class LeapRosPublisher(Node, leap.Listener):
    """Reçoit les trames du SDK Ultraleap et publie chaque trame nouvelle une seule fois."""

    def __init__(self, conn):
        """Crée les publieurs et le minuteur de publication (100 Hz, ne republie jamais une trame)."""
        Node.__init__(self, "leap_motion_publisher")
        leap.Listener.__init__(self)
        self.conn = conn
        self.pubs = {
            side: {
                "wrist": self.create_publisher(PoseStamped, f"/leap_motion/{side}/wrist_pose", 10),
                "fingers": self.create_publisher(PoseArray, f"/leap_motion/{side}/fingers", 10),
            }
            for side in ("left", "right")
        }
        self._lock = threading.Lock()
        self._frame = None  # (numéro de trame, horodatage ROS de capture, mains)
        self._last_published_id = None
        self._n_errors = 0
        self.logged_first_frame = False
        self.timer = self.create_timer(0.01, self.publish_cb)

    def on_connection_event(self, event):
        """Passe le capteur en mode bureau."""
        self.get_logger().info("Connexion établie avec leapd.")
        self.conn.set_tracking_mode(leap.TrackingMode.Desktop)

    def on_device_event(self, event):
        """Signale le capteur."""
        self.get_logger().info("Capteur Leap Motion détecté.")

    def on_device_lost_event(self, event):
        """Signale la perte du capteur : plus aucune trame ne sera publiée."""
        self.get_logger().error("Capteur Leap Motion PERDU : plus rien n'est publié.")

    def on_tracking_event(self, event):
        """Mémorise la trame avec son horodatage de capture (horloge ROS à la réception du SDK)."""
        stamp = self.get_clock().now().to_msg()
        try:
            hands = {"left": None, "right": None}
            for hand in event.hands:
                side = "left" if hand.type == leap.HandType.Left else "right"
                wp = hand.arm.next_joint
                wq = hand.palm.orientation
                wx, wy, wz = wp.x * 0.001, wp.y * 0.001, wp.z * 0.001
                qwx, qwy, qwz, qww = float(wq.x), float(wq.y), float(wq.z), float(wq.w)
                fingers = []
                for idx in range(5):
                    distal = hand.digits[idx].bones[3]
                    tip = distal.next_joint
                    fq = distal.rotation
                    lx, ly, lz = rotate_vec_by_inv_quat(
                        tip.x * 0.001 - wx, tip.y * 0.001 - wy, tip.z * 0.001 - wz, qwx, qwy, qwz, qww
                    )
                    fingers.append((lx, ly, lz, float(fq.x), float(fq.y), float(fq.z), float(fq.w)))
                hands[side] = {"wrist": (wx, wy, wz, qwx, qwy, qwz, qww), "fingers": fingers}
            with self._lock:
                self._frame = (int(event.tracking_frame_id), stamp, hands)
            if not self.logged_first_frame and (hands["left"] or hands["right"]):
                self.get_logger().info("Flux poignet + 5 doigts actif sur /leap_motion/*.")
                self.logged_first_frame = True
        except Exception:  # noqa: BLE001 - écrit à chaque fois : une trame illisible ne passe pas inaperçue
            self._n_errors += 1
            self.get_logger().error(
                f"Erreur n°{self._n_errors} dans on_tracking_event :\n{traceback.format_exc()}"
            )

    def publish_cb(self):
        """Publie la dernière trame si elle est nouvelle ; sinon ne publie rien."""
        with self._lock:
            frame = self._frame
        if frame is None or frame[0] == self._last_published_id:
            return
        self._last_published_id = frame[0]
        frame_id, stamp, hands = frame
        for side, hand_data in hands.items():
            if hand_data is None:
                continue
            wx, wy, wz, qwx, qwy, qwz, qww = hand_data["wrist"]
            wrist_msg = PoseStamped()
            wrist_msg.header.stamp = stamp
            wrist_msg.header.frame_id = "leap_motion"
            wrist_msg.pose.position.x, wrist_msg.pose.position.y, wrist_msg.pose.position.z = wx, wy, wz
            o = wrist_msg.pose.orientation
            o.x, o.y, o.z, o.w = qwx, qwy, qwz, qww
            self.pubs[side]["wrist"].publish(wrist_msg)

            fingers_msg = PoseArray()
            fingers_msg.header.stamp = stamp
            fingers_msg.header.frame_id = f"leap_{side}_wrist"
            for lx, ly, lz, fqx, fqy, fqz, fqw in hand_data["fingers"]:
                p = Pose()
                p.position.x, p.position.y, p.position.z = lx, ly, lz
                p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = fqx, fqy, fqz, fqw
                fingers_msg.poses.append(p)
            self.pubs[side]["fingers"].publish(fingers_msg)


def main():
    """Ouvre le capteur et publie jusqu'à Ctrl-C."""
    rclpy.init()
    conn = leap.Connection()
    node = LeapRosPublisher(conn)
    conn.add_listener(node)
    with conn.open(), contextlib.suppress(KeyboardInterrupt):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
