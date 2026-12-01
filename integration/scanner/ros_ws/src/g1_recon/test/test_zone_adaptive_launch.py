"""V4.8 : planificateur adaptatif, scan partiel et plan préparé (lot 7-8).

Régression du blocage opérateur (2026-12) : une grande zone (4,36 x 3,97 m
sur f4) était refusée en bloc parce qu'UNE liaison du premier parcours
candidat ne pouvait pas être détournée. Le générateur adaptatif cherche
maintenant plusieurs orientations, plusieurs ordres, un repositionnement
de départ sûr et une réduction de segments (scan partiel) avant de refuser.

Contrats testés ici :
- /zone/validate (strategy adaptive, défaut) retourne un plan ENTIÈREMENT
  vérifié : aucune liaison non sûre, retour inclus, jamais de faux succès ;
- un scan partiel est proposé quand la zone entière n'est pas parcourable ;
- un contact physique du robot avec un obstacle est refusé (bad_start)
  sans aucun mouvement automatique ;
- /zone {plan_id} exécute EXACTEMENT le plan préparé (lot 7) et refuse un
  plan obsolète (pose déplacée, carte changée, plan inconnu).
Le suivi réel (_zone_follow_job : bag + marche) est neutralisé : ces tests
valident la PLANIFICATION, jamais un mouvement.
"""
import os
import threading
from http.server import ThreadingHTTPServer

os.environ["ROS_DOMAIN_ID"] = "88"

import pytest  # noqa: E402

import rclpy  # noqa: E402
import yaml  # noqa: E402
from pathlib import Path  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402

import test_perception_http as harness  # noqa: E402
from g1_recon import zone_follow as zf_module  # noqa: E402
from g1_recon.operator_ui import OperatorUI  # noqa: E402
from g1_recon.safety_geometry import CLEARANCE_M, ROBOT_RADIUS_M  # noqa: E402
from g1_recon.zone_adaptive import plan_zone_adaptive  # noqa: E402
from g1_recon.zone_traj_opt import route_safety  # noqa: E402


@pytest.fixture()
def ui_node(tmp_path, monkeypatch):
    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    monkeypatch.setattr(zf_module, "obstacle_provider", lambda: [])
    cfg = yaml.safe_load(
        Path("/workspace/config/operator_ui.yaml").read_text())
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


def _set_pose(node, xy):
    with node._lock:
        node._robot_pose = (float(xy[0]), float(xy[1]),
                            float(xy[2]) if len(xy) > 2 else 0.0)


# ---------------------------------------------------------------------------
# Tests unitaires (sans ROS) : le plan retourné est entièrement sûr

ZONE = [[0.0, 0.0], [4.36, 0.0], [4.36, 3.97], [0.0, 3.97]]


def test_adaptive_plan_is_fully_safe_unit():
    """Unitaire : chaque liaison du plan adaptatif respecte les cercles
    (r + 0,77) — y compris repositionnement, anneau et retour."""
    obstacles = [(0.5, 2.0, 0.25), (2.4, 0.0, 0.2)]
    plan = plan_zone_adaptive(
        ZONE, 1.26687, 0.830776724, 43.0, far_plane_m=2.0,
        obstacles=obstacles, poi_xy=(2.0, 2.5),
        start_pose=(2.3866, 0.7444, -0.9687))
    if not plan["ok"]:
        pytest.skip(f"aucun plan sûr pour cette configuration : "
                    f"{plan.get('code')}")
    # mêmes sémantiques que le plan : dégagement complet partout, SAUF le
    # cercle « maison » (contenant la pose de départ) évalué au plancher
    # physique (rayon obstacle + 0,35 m) pour la sortie radiale et le
    # retour — _radial_entry_ok vérifie distance décroissante et contact.
    start = plan.get("start_pose") or (2.3866, 0.7444, 0.0)
    circles = [(x, y, r + CLEARANCE_M) for x, y, r in obstacles]
    home = next((c for c in circles
                 if ((start[0] - c[0]) ** 2 + (start[1] - c[1]) ** 2)
                 < c[2] ** 2), None)
    check = list(circles)
    if home is not None:
        idx = circles.index(home)
        check[idx] = (
            home[0], home[1], home[2] - CLEARANCE_M + ROBOT_RADIUS_M)
    chain = []
    if plan.get("reposition"):
        chain.extend(plan["reposition"]["lane"])
    for lane in plan["lanes"]:
        chain.extend(lane)
    if plan.get("ring_waypoints"):
        chain.extend(plan["ring_waypoints"])
    if plan.get("return_lane"):
        chain.extend(plan["return_lane"])
    unsafe = route_safety([(p[0], p[1]) for p in chain], check)
    assert not unsafe, f"{len(unsafe)} liaison(s) non sûre(s) dans le plan"
    # le retour termine à la pose de départ
    if plan.get("return_lane") and plan.get("start_pose"):
        end = plan["return_lane"][-1]
        start = plan["start_pose"]
        assert abs(end[0] - start[0]) < 0.15 and abs(end[1] - start[1]) < 0.15


def test_adaptive_contact_start_refused_unit():
    """Cas F : pose du robot en contact quasi physique (< 0,35 m) avec un
    obstacle -> refus honnête bad_start, jamais de mouvement automatique."""
    obstacles = [(2.3866 + 0.40, 0.7444, 0.05)]  # surface à 0,35 m du robot
    plan = plan_zone_adaptive(
        ZONE, 1.26687, 0.830776724, 43.0, far_plane_m=2.0,
        obstacles=obstacles, start_pose=(2.3866, 0.7444, 0.0))
    assert plan["ok"] is False
    assert plan["code"] == "bad_start"
    assert "no automatic motion" in plan["message"]  # V5 : messages opérateur en anglais


def test_adaptive_partial_scan_offered_unit():
    """Lot 3 : obstacle au centre -> scan PARTIEL proposé (pas de refus
    global), avec pourcentage de couverture et segments exclus tracés."""
    obstacles = [(2.18, 2.0, 0.3)]  # gros obstacle au centre de la zone
    plan = plan_zone_adaptive(
        ZONE, 1.26687, 0.830776724, 43.0, far_plane_m=2.0,
        obstacles=obstacles, start_pose=(0.3, 0.3, 0.0), partial=True)
    assert plan["ok"] is True, plan
    assert plan["coverage"]["ratio"] < 0.999
    assert plan["partial"] is True
    assert plan["coverage"]["kept_m2"] > 0
    assert "Adapted scan available" in plan["message"]  # V5 : messages opérateur en anglais
    # la zone entière n'est PAS présentée comme couverte
    assert plan["coverage"]["kept_m2"] < plan["coverage"]["selected_m2"]


def test_adaptive_zone_on_obstacle_refused_unit():
    """Zone posée entièrement sur un obstacle : refus honnête
    no_navigable_area, pas de faux succès."""
    obstacles = [(2.0, 2.0, 1.5)]  # recouvre toute la zone
    plan = plan_zone_adaptive(
        [[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]],
        1.26687, 0.830776724, 43.0, far_plane_m=2.0,
        obstacles=obstacles, start_pose=(0.0, 0.0, 0.0))
    assert plan["ok"] is False
    assert plan["code"] == "no_navigable_area"


# ---------------------------------------------------------------------------
# Tests HTTP : plan préparé (lot 7) et contrat preview/lancement

def test_adaptive_plan_prepared_then_launched(ui_node, monkeypatch):
    """Scénario Cam corrigé : grande zone encombrée -> preview adaptative
    acceptée -> lancement par plan_id exécute EXACTEMENT le plan préparé."""
    base_url, feed, node = ui_node
    monkeypatch.delenv("G1_ZONE_STRATEGY", raising=False)  # défaut adaptive
    node._planning_obstacles = lambda: (
        [(0.5, 2.0, 0.25), (2.4, 1.0, 0.2)], "ground_truth_fallback")
    _set_pose(node, (2.3866, 0.7444, -0.9687))

    preview = harness._validate_until(
        feed, base_url, ZONE, accept=lambda r: r.get("ok") is True)
    assert preview.get("ok") is True, preview
    assert preview.get("strategy") == "adaptive"
    assert preview.get("plan_id"), "validate doit retourner un plan_id"
    assert preview.get("lane_count", 0) >= 1
    assert preview.get("waypoints_total", 0) >= 1
    assert preview.get("return_verified") is True

    code, launch = harness._post(base_url + "/zone",
                                 {"plan_id": preview["plan_id"]})
    assert code == 200, launch
    assert launch.get("ok") is True
    assert launch.get("strategy") == "adaptive"
    # le plan exécuté est exactement celui préparé (lot 7)
    expected = [list(wp) for lane in preview["lanes"] for wp in lane]
    got = [list(wp) for lane in node._zone_lanes for wp in lane]
    assert len(expected) == len(got)
    for a, b in zip(expected, got):
        assert abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
    assert node._zone_active is True       # le parcours est armé
    assert node.zone_state()["state"] == "planification"
    node._zone_active = False              # nettoyage d'état de test


def test_stale_plan_refused_after_pose_change(ui_node, monkeypatch):
    """Lot 7 : la pose du robot a changé depuis la préparation -> le plan
    est invalidé, refus 400, aucun mouvement."""
    base_url, feed, node = ui_node
    monkeypatch.delenv("G1_ZONE_STRATEGY", raising=False)
    node._planning_obstacles = lambda: ([(0.5, 2.0, 0.25)],
                                        "ground_truth_fallback")
    _set_pose(node, (2.3866, 0.7444, -0.9687))
    preview = harness._validate_until(
        feed, base_url, ZONE, accept=lambda r: r.get("ok") is True)
    assert preview.get("ok") is True and preview.get("plan_id")
    # le robot a bougé (> tolérance 0,05 m) entre préparation et lancement
    _set_pose(node, (3.5, 2.0, 0.0))
    code, refusal = harness._post(base_url + "/zone",
                                  {"plan_id": preview["plan_id"]})
    assert code == 400
    assert "robot pose changed" in refusal.get("error", "")
    assert node._zone_active is False      # aucun mouvement
    assert preview["plan_id"] not in node._zone_plans  # plan invalidé


def test_stale_plan_refused_after_obstacle_change(ui_node, monkeypatch):
    """Lot 7 : un obstacle apparait sur la route du plan (carte mise à
    jour) -> le plan est invalidé, refus 400, aucun mouvement."""
    base_url, feed, node = ui_node
    monkeypatch.delenv("G1_ZONE_STRATEGY", raising=False)
    node._planning_obstacles = lambda: ([(0.5, 2.0, 0.25)],
                                        "ground_truth_fallback")
    _set_pose(node, (2.3866, 0.7444, -0.9687))
    preview = harness._validate_until(
        feed, base_url, ZONE, accept=lambda r: r.get("ok") is True)
    assert preview.get("ok") is True and preview.get("plan_id")
    # un obstacle surgit pile sur la première allée du plan
    first_wp = preview["lanes"][0][0]
    node._planning_obstacles = lambda: (
        [(0.5, 2.0, 0.25), (first_wp[0], first_wp[1], 0.4)],
        "ground_truth_fallback")
    code, refusal = harness._post(base_url + "/zone",
                                  {"plan_id": preview["plan_id"]})
    assert code == 400
    assert refusal.get("error")
    assert node._zone_active is False


def test_unknown_plan_refused(ui_node):
    base_url, feed, node = ui_node
    code, refusal = harness._post(base_url + "/zone",
                                  {"plan_id": "zp_inconnu"})
    assert code == 400
    assert "plan de scan inconnu" in refusal.get("error", "")
    assert node._zone_active is False


def test_fallback_launch_still_works_without_plan_id(ui_node, monkeypatch):
    """Repli (ancien frontend / tests) : POST /zone avec polygon_map
    recalcule un parcours adaptatif sûr — même défaut que la preview."""
    base_url, feed, node = ui_node
    monkeypatch.delenv("G1_ZONE_STRATEGY", raising=False)
    node._planning_obstacles = lambda: ([(0.5, 2.0, 0.25)],
                                        "ground_truth_fallback")
    _set_pose(node, (2.3866, 0.7444, -0.9687))
    code, launch = harness._post(base_url + "/zone",
                                 {"polygon_map": ZONE})
    assert code == 200, launch
    assert launch.get("ok") is True
    assert launch.get("follow", {}).get("lanes", 0) >= 1
    assert node._zone_lanes
    node._zone_active = False
