"""Configuration, posture, et publieur Leap (avec des modules ROS/Leap factices)."""

from __future__ import annotations

import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest
import yaml

from g1d_mains.config import CONFIG_DEFAUT, charger, pose_posture
from g1d_mains.tests.conftest import DEPLOY


def test_config_par_defaut_valide():
    cfg = charger()
    assert float(cfg["pince"]["q_ouverte_rad"]) <= 5.2


def test_posture_avant_bras_horizontaux(cfg):
    pose = pose_posture(cfg)
    assert pose[18] == 0.0 and pose[25] == 0.0  # coudes : axe de roulis du poignet horizontal
    assert pose[16] == pytest.approx(-pose[23])  # roll d'épaule symétrique
    assert all(pose[i] == 0.0 for i in (19, 20, 21, 26, 27, 28))


def test_config_dangereuse_refusee(tmp_path):
    brut = yaml.safe_load(CONFIG_DEFAUT.read_text(encoding="utf-8"))
    brut["pince"]["q_ouverte_rad"] = 5.35
    brut["poignets"]["signe"] = [1, 1, 0.5]
    chemin = tmp_path / "c.yaml"
    chemin.write_text(yaml.safe_dump(brut), encoding="utf-8")
    with pytest.raises(ValueError, match="q_ouverte_rad") as e:
        charger(chemin)
    assert "signe" in str(e.value)


@pytest.fixture
def publieur(monkeypatch):
    """Charge leap_ros_publisher.py avec des modules leap / rclpy / geometry_msgs factices."""

    class Noeud:
        def __init__(self, nom):
            self.publies = []

        def create_publisher(self, typ, topic, qos):
            return SimpleNamespace(publish=lambda msg, t=topic: self.publies.append((t, msg)))

        def create_timer(self, periode, rappel):
            return None

        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: "stamp"))

        def get_logger(self):
            return SimpleNamespace(info=lambda m: None, error=lambda m: None)

    def msg_type(**champs):
        class Msg:
            def __init__(self):
                for k, v in champs.items():
                    setattr(self, k, v())

        return Msg

    point = lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0)  # noqa: E731
    quat = lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)  # noqa: E731
    entete = lambda: SimpleNamespace(stamp=None, frame_id="")  # noqa: E731
    geom = types.ModuleType("geometry_msgs.msg")
    geom.Pose = msg_type(position=point, orientation=quat)
    geom.PoseStamped = msg_type(
        header=entete, pose=lambda: SimpleNamespace(position=point(), orientation=quat())
    )
    geom.PoseArray = msg_type(header=entete, poses=list)
    leap = types.ModuleType("leap")
    leap.Listener = type("Listener", (), {"__init__": lambda self: None})
    leap.HandType = SimpleNamespace(Left="L", Right="R")
    rclpy = types.ModuleType("rclpy")
    rclpy_node = types.ModuleType("rclpy.node")
    rclpy_node.Node = Noeud
    for nom, mod in {
        "leap": leap,
        "rclpy": rclpy,
        "rclpy.node": rclpy_node,
        "geometry_msgs": types.ModuleType("g"),
        "geometry_msgs.msg": geom,
    }.items():
        monkeypatch.setitem(sys.modules, nom, mod)
    spec = importlib.util.spec_from_file_location("leap_pub", DEPLOY / "deploy_mujoco/leap_ros_publisher.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evenement(numero, mains):
    def main(cote):
        v = SimpleNamespace(x=0.0, y=200.0, z=0.0)
        os_ = SimpleNamespace(next_joint=v, rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))
        return SimpleNamespace(
            type=cote,
            arm=SimpleNamespace(next_joint=v),
            palm=SimpleNamespace(orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)),
            digits=[SimpleNamespace(bones=[os_] * 4)] * 5,
        )

    return SimpleNamespace(tracking_frame_id=numero, hands=[main(c) for c in mains])


def test_publieur_ne_repete_pas_une_trame(publieur):
    noeud = publieur.LeapRosPublisher(conn=None)
    noeud.on_tracking_event(_evenement(1, ["L"]))
    noeud.publish_cb()
    noeud.publish_cb()
    noeud.publish_cb()
    assert len(noeud.publies) == 2  # une trame : poignet + doigts, une seule fois
    noeud.on_tracking_event(_evenement(2, []))  # main sortie du champ
    noeud.publish_cb()
    assert len(noeud.publies) == 2
    noeud.on_tracking_event(_evenement(3, ["L", "R"]))
    noeud.publish_cb()
    assert len(noeud.publies) == 6
    assert all(topic.startswith("/leap_motion/") and "pinch_gap" not in topic for topic, _ in noeud.publies)


def test_posture_du_yaml_met_les_avant_bras_a_l_horizontale(cfg):
    from g1d_mains.outils.inclinaison_avant_bras import inclinaison_deg
    from g1d_mains.slots import AXES_BRAS, BRAS

    pose = pose_posture(cfg)
    for cote in ("left", "right"):
        angles = {axe: pose[i] for axe, i in zip(AXES_BRAS, BRAS[cote], strict=True)}
        assert abs(inclinaison_deg(cote, angles)) < 0.5
    assert inclinaison_deg("left", {"elbow": 1.2}) < -60.0  # bras pendant : avant-bras vers le bas
