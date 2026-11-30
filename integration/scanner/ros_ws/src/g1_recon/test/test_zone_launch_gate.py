"""Hotfix V4.3 : lancement effectif d'une zone acceptée en prévisualisation.

Régression du TypeError "'float' object is not subscriptable" (2026-11-28) :
handle_zone passait à _safety_gate la liste PLATE de waypoints de
plan_zone_follow sous la clé "lanes", contracte qui attend des allées
imbriquées (comme validate_zone). La prévisualisation acceptait, le
lancement plantait (500) — avant toute publication (aucun mouvement).

Scénario reproduit ici sur VRAIS topics ROS (flux nadir synthétique) :
1. carte RGB-D construite ;
2. /zone/validate accepte la zone (capteurs_rgbd) ;
3. POST /zone (lancement effectif) -> 200, aucune TypeError ;
4. une zone invalide reste refusée en 400 français.
Le suivi réel (_zone_follow_job : bag + marche) est neutralisé sur
l'instance : ces tests valident la PLANIFICATION, jamais un mouvement.
"""
import json
import os
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

os.environ["ROS_DOMAIN_ID"] = "88"

import pytest  # noqa: E402

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402

import test_perception_http as harness  # noqa: E402
from g1_recon import zone_follow as zf_module  # noqa: E402
from g1_recon.operator_ui import OperatorUI  # noqa: E402


@pytest.fixture()
def ui_node(tmp_path, monkeypatch):
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    monkeypatch.setattr(zf_module, "obstacle_provider", lambda: [])
    import yaml
    cfg = yaml.safe_load(Path("/workspace/config/operator_ui.yaml").read_text())
    cfg["operator_ui"]["port"] = 0
    path = tmp_path / "operator_ui_test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    node = OperatorUI(config_path=str(path))
    # PAS de mouvement : le job de suivi (bag + cmd_vel) est un no-op ; le
    # test s'arrête à la planification + publication du polygone.
    node._zone_follow_job = lambda *args, **kwargs: None
    server = ThreadingHTTPServer((node.cfg["host"], 0), node.make_handler())
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    feed = harness.FrameFeed()
    yield f"http://127.0.0.1:{server.server_address[1]}", feed, node
    feed.stop()
    server.shutdown()
    server.server_close()
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.try_shutdown()


ZONE_CONNUE = [[0.35, 0.35], [2.0, 0.35], [2.0, 2.0], [0.35, 2.0]]


def test_launch_accepted_zone_after_preview(ui_node, monkeypatch):
    """Scénario exact de Cam : preview OK -> lancement sans TypeError."""
    base_url, feed, node = ui_node
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    preview = harness._validate_until(
        feed, base_url, ZONE_CONNUE, accept=lambda r: r.get("ok") is True)
    assert preview.get("ok") is True, preview
    assert preview.get("obstacle_source") == "capteurs_rgbd"

    code, launch = harness._post(base_url + "/zone",
                                 {"polygon_map": ZONE_CONNUE})
    assert code == 200, launch          # avant fix : 500 TypeError
    assert launch.get("ok") is True
    assert launch.get("obstacle_source") == "capteurs_rgbd"
    # le plan est structuré : allées imbriquées, waypoints exploitables
    assert launch.get("follow", {}).get("lanes", 0) >= 1
    assert node._zone_lanes and isinstance(node._zone_lanes[0], list)
    # le gate capteurs a bien été appliqué (pas de contournement GT)
    assert launch.get("obstacle_source") != "ground_truth_fallback"
    node._zone_active = False            # nettoyage d'état de test


def test_launch_invalid_zone_still_refused(ui_node, monkeypatch):
    base_url, feed, node = ui_node
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    harness._feed_grid(feed, base_url, ring=2)
    harness._wait_ingested(base_url, 22)
    # zone de 0,30 m de côté : trop petite (MIN_ZONE_SIZE_M)
    code, refusal = harness._post(base_url + "/zone", {"polygon_map":
        [[0.0, 0.0], [0.3, 0.0], [0.3, 0.3], [0.0, 0.3]]})
    assert code == 400
    assert refusal.get("error")
    assert node._zone_active is False    # aucun lancement, aucun mouvement


def test_safety_gate_contract_matches_handle_zone(ui_node, monkeypatch):
    """Contrat : _safety_gate consomme la sortie de split_lanes(plan_zone_follow)
    — la structure exacte que handle_zone passe désormais (et que validate_zone
    produisait déjà). Aucune TypeError, verdict honnête."""
    base_url, feed, node = ui_node
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    harness._feed_grid(feed, base_url, ring=2)
    harness._wait_ingested(base_url, 22)
    import numpy as np
    from g1_recon.zone_follow import plan_zone_follow, split_lanes
    lanes, info = plan_zone_follow(
        np.asarray(ZONE_CONNUE, dtype=np.float64), node._far_plane(),
        poi_xy=None, obstacles=node._perception.obstacles(1e12))
    assert lanes and isinstance(lanes[0], (tuple, list))  # liste plate
    probe = {"obstacle_source": "capteurs_rgbd",
             "lanes": split_lanes(lanes, info["lane_spacing_m"])}
    gate_ok, payload = node._safety_gate(probe)   # avant fix : TypeError
    assert gate_ok is True and payload is None


def test_launch_accepts_zone_with_verified_detours(ui_node, monkeypatch):
    """C2 (mission trajectoires) : une liaison droite entre deux points
    d'allée qui traverserait le cercle de dégagement (0,77 m) reçoit des
    détours VÉRIFIÉS (arc hors clearance) — en prévisualisation comme au
    lancement (même contrat). Jamais traversée en silence comme en P0."""
    base_url, feed, node = ui_node
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    harness._feed_grid(feed, base_url, ring=2)
    harness._wait_ingested(base_url, 22)
    # obstacle au centre de la zone (GT étiquetée suffit : le contrôle des
    # transitions est indépendant de la source)
    node._planning_obstacles = lambda: ([(0.0, 0.0, 0.2)],
                                        "ground_truth_fallback")
    # zone 4x4 : avec la convention V4.7 (cercle r+0,77 = 0,97 m ici), une
    # zone 2,4x1,4 est légitimement trop étroite ; 4x4 laisse des allées
    # complètes au-dessus/en-dessous du cercle.
    zone = [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]]
    preview = harness._validate_until(
        feed, base_url, zone, accept=lambda r: True)
    # la prévisualisation montre le parcours exécutable avec détours
    assert preview.get("detour_points", 0) >= 1, preview
    assert preview.get("unsafe_transitions", 0) == 0, preview
    # le lancement est accepté : détours planifiés, aucun mouvement (job
    # neutralisé par la fixture)
    code, body = harness._post(base_url + "/zone", {"polygon_map": zone})
    assert code == 200, body
    assert body.get("detour_points", 0) >= 1, body
    assert node._zone_active is True
    # les allées stockées contiennent les points de détour et restent sûres
    from g1_recon.zone_route import ROBOT_RADIUS_M, SAFETY_MARGIN_M
    from g1_recon.zone_traj_opt import route_safety
    circles = [(0.0, 0.0, 0.2 + ROBOT_RADIUS_M + SAFETY_MARGIN_M)]
    flat = [wp for lane in node._zone_lanes for wp in lane]
    assert route_safety([(p[0], p[1]) for p in flat], circles) == []


def test_launch_refused_when_detour_impossible(ui_node, monkeypatch):
    """C2 : quand un point du parcours est DÉJÀ dans un cercle de
    dégagement (ici un waypoint de l'anneau POI à 0,2 m du centre d'un
    obstacle), aucun détour n'est possible — prévisualisation honnête et
    lancement refusé, aucun mouvement."""
    base_url, feed, node = ui_node
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")  # sémantique P0
    harness._feed_grid(feed, base_url, ring=2)
    harness._wait_ingested(base_url, 22)
    # obstacle en (0,0) ; POI en (1.0, 0.0) : le waypoint d'anneau
    # (0.2, 0.0) est à 0,2 m du centre d'obstacle -> irréparable
    node._planning_obstacles = lambda: ([(0.0, 0.0, 0.2)],
                                        "ground_truth_fallback")
    # zone 4x4 valide en elle-même (convention r+0,77) : le seul motif de
    # refus doit être l'anneau POI irréparable
    zone = [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]]
    preview = harness._validate_until(
        feed, base_url, zone, accept=lambda r: True,
        poi_map=[1.0, 0.0, 0.0])
    # Lot 3 V4.7 : la preview refuse désormais au lieu d'avertir —
    # même verdict que le lancement, jamais un scan déjà condamné.
    assert preview.get("ok") is False, preview
    assert preview.get("code") == "unsafe_route", preview
    assert preview.get("unsafe_transitions", 0) >= 1, preview
    code, refusal = harness._post(base_url + "/zone",
                                  {"polygon_map": zone,
                                   "poi_map": [1.0, 0.0, 0.0]})
    assert code == 400, refusal
    assert "clearance" in refusal.get("error", "")
    assert node._zone_active is False


def test_optimized_strategy_preview_and_launch_agree(ui_node, monkeypatch):
    """Lot 3/4 V4.7 : G1_ZONE_STRATEGY=optimized (P3). La prévisualisation
    ET le lancement planifient avec plan_zone_route_optimized (mêmes
    règles, mêmes cercles) ; la route complète (départ, allées, anneau,
    retour) est vérifiée sans transition non sûre ; aucun mouvement."""
    monkeypatch.setenv("G1_ZONE_STRATEGY", "optimized")
    base_url, feed, node = ui_node
    harness._feed_grid(feed, base_url, ring=2)
    harness._wait_ingested(base_url, 22)
    node._planning_obstacles = lambda: ([(0.0, 0.0, 0.2)],
                                        "ground_truth_fallback")
    zone = [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]]
    preview = harness._validate_until(
        feed, base_url, zone, accept=lambda r: r.get("ok") is True)
    assert preview.get("ok") is True, preview
    assert preview.get("strategy") == "optimized", preview
    from g1_recon.zone_route import ROBOT_RADIUS_M, SAFETY_MARGIN_M
    from g1_recon.zone_traj_opt import route_safety
    circles = [(0.0, 0.0, 0.2 + ROBOT_RADIUS_M + SAFETY_MARGIN_M)]
    flat_preview = [wp for lane in preview["lanes"] for wp in lane]
    assert route_safety([(p[0], p[1]) for p in flat_preview],
                        circles) == [], preview["lanes"]
    # lancement : même plan, aucun mouvement (job neutralisé)
    code, body = harness._post(base_url + "/zone", {"polygon_map": zone})
    assert code == 200, body
    assert node._zone_active is True
    flat_launch = [wp for lane in node._zone_lanes for wp in lane]
    assert route_safety([(p[0], p[1]) for p in flat_launch],
                        circles) == []


def test_default_strategy_is_optimized(ui_node, monkeypatch):
    """V4.8 : le défaut est passé à "adaptive" (générateur multi-stratégies
    + scan partiel) — le blocage opérateur mesuré sur f4 (grande zone
    refusée pour UNE liaison du premier candidat) n'est plus acceptable.
    P3 ("optimized") et P0 ("reference") restent disponibles."""
    monkeypatch.delenv("G1_ZONE_STRATEGY", raising=False)
    base_url, feed, node = ui_node
    harness._feed_grid(feed, base_url, ring=2)
    harness._wait_ingested(base_url, 22)
    node._planning_obstacles = lambda: ([(0.0, 0.0, 0.2)],
                                        "ground_truth_fallback")
    zone = [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]]
    preview = harness._validate_until(
        feed, base_url, zone, accept=lambda r: r.get("ok") is True)
    assert preview.get("strategy") == "adaptive", preview
    # P3 toujours accessible
    monkeypatch.setenv("G1_ZONE_STRATEGY", "optimized")
    preview3 = harness._validate_until(
        feed, base_url, zone, accept=lambda r: r.get("ok") is True)
    assert preview3.get("strategy") == "optimized", preview3
    # P0 toujours accessible
    monkeypatch.setenv("G1_ZONE_STRATEGY", "reference")
    preview0 = harness._validate_until(
        feed, base_url, zone, accept=lambda r: r.get("ok") is True)
    assert preview0.get("strategy") == "reference", preview0
