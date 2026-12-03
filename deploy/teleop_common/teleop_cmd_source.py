"""
teleop_cmd_source.py — réception côté robot (simulation OU réel) des commandes
de l'interface web de téléopération.

Contrat ROS 2 (identique en simulation et sur le vrai G1) :
    /g1/cmd_vel        geometry_msgs/Twist   vitesses SI, REP-103 (x avant, y gauche, z lacet CCW)
    /g1/teleop/estop   std_msgs/Bool         arrêt d'urgence verrouillé côté serveur

Sécurité côté consommateur (défense en profondeur, indépendante du serveur) :
  * watchdog : sans message depuis `timeout` s -> source inactive, vitesse nulle ;
  * estop True -> vitesse nulle ;
  * la source ne publie rien et ne pilote rien : elle se contente d'exposer la
    dernière commande fraîche.

rclpy est importé paresseusement : si ROS 2 n'est pas disponible, `start()`
retourne None et le consommateur garde son comportement d'origine.
"""

from __future__ import annotations

import threading
import time


class TeleopCmdSource:
    def __init__(self, cmd_topic: str = "/g1/cmd_vel", estop_topic: str = "/g1/teleop/estop",
                 timeout: float = 0.5, node_name: str = "g1_teleop_consumer"):
        self.cmd_topic, self.estop_topic = cmd_topic, estop_topic
        self.timeout = float(timeout)
        self.node_name = node_name
        self._lock = threading.Lock()
        self._cmd = (0.0, 0.0, 0.0)
        self._cmd_t = -1e9
        self._estop = False
        self._estop_t = -1e9
        self._node = None

    # ---------------------------------------------------------------- ROS
    @classmethod
    def start(cls, **kw) -> "TeleopCmdSource | None":
        src = cls(**kw)
        try:
            import rclpy
            from geometry_msgs.msg import Twist
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from std_msgs.msg import Bool
        except Exception as exc:                      # ROS 2 non sourcé / absent
            print(f"[TELEOP] ROS 2 indisponible ({exc}) : téléopération web désactivée.", flush=True)
            return None
        if not rclpy.ok():
            rclpy.init()
        node = Node(src.node_name)
        node.create_subscription(Twist, src.cmd_topic, src._on_cmd, 10)
        node.create_subscription(Bool, src.estop_topic, src._on_estop, 10)
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        threading.Thread(target=ex.spin, daemon=True, name="teleop-cmd-source").start()
        src._node = node
        print(f"[TELEOP] écoute {src.cmd_topic} + {src.estop_topic} (watchdog {src.timeout:.1f} s)", flush=True)
        return src

    def _on_cmd(self, msg) -> None:
        with self._lock:
            self._cmd = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
            self._cmd_t = time.monotonic()

    def _on_estop(self, msg) -> None:
        with self._lock:
            self._estop = bool(msg.data)
            self._estop_t = time.monotonic()

    # ----------------------------------------------------------- lecture
    def active(self) -> bool:
        """Vrai tant que le serveur de téléopération publie (watchdog)."""
        with self._lock:
            return (time.monotonic() - self._cmd_t) <= self.timeout

    def estop(self) -> bool:
        with self._lock:
            return self._estop and (time.monotonic() - self._estop_t) <= self.timeout * 4

    def velocity(self) -> tuple[float, float, float]:
        """(vx, vy, wz) en SI ; zéro si périmé ou en arrêt d'urgence."""
        with self._lock:
            fresh = (time.monotonic() - self._cmd_t) <= self.timeout
            stop = self._estop and (time.monotonic() - self._estop_t) <= self.timeout * 4
            return self._cmd if (fresh and not stop) else (0.0, 0.0, 0.0)
