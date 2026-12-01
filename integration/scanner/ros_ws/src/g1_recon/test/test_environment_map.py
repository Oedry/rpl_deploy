"""V4.2: real scene geometry + pure zone validation for the console map.

Covers:
- scene geometry from ground truth (f4) and the recon.yaml fallback
  (default calibration scene) — never invented;
- validate_zone: pure planner reuse, size limits, translated French
  messages (the old raw "moins de deux points d'allée" must never reach
  the operator as-is);
- automatic zone proposal grown until the EXISTING planner accepts it;
- HTTP: GET /environment/map (with live robot pose from map->pelvis),
  POST /zone/validate, POST /selection/propose, and POST /zone accepting
  a map-frame polygon (top-down selection -> same publication path).
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

# Domaine DDS isolé : indispensable, une session opérateur réelle peut tourner
# sur le domaine 0 en parallèle (même piège que test_operator_ui_http.py).
os.environ["ROS_DOMAIN_ID"] = "88"

from g1_recon.environment_map import (
    CLEARANCE_M,
    MIN_ZONE_SIZE_M,
    friendly_plan_error,
    map_bounds,
    polygon_size_m,
    propose_zone_around,
    scene_objects,
    validate_zone,
)
from g1_recon.console_page import PAGE
from g1_recon.perception import heading_endpoint_xy
from g1_recon.zone_selection import ZoneSelectionError

V4_SCENES = Path("/workspace/data/v4_scenes")
F4_XML = V4_SCENES / "f4_obstacles_multiples/scene.xml"

# tests sans session réelle : obstacles neutralisés au niveau HTTP


def _js_function_source(name):
    start = PAGE.index(f"function {name}(")
    end = PAGE.index("\nfunction ", start + 1)
    return PAGE[start:end]


def test_bev_canvas_uses_css_pixels_and_map_heading():
    world_to_screen = _js_function_source("world2scr")
    screen_to_world = _js_function_source("scr2world")
    assert "c.clientWidth/2" in world_to_screen
    assert "c.clientHeight/2 -" in world_to_screen
    assert "c.clientWidth/2" in screen_to_world
    assert "c.clientHeight/2 - py" in screen_to_world
    assert "c.width/2" not in world_to_screen + screen_to_world

    robot = _js_function_source("drawRobot")
    assert "world2scr(heading[0], heading[1])" in robot
    assert "ctx.rotate(screenHeading)" in robot
    assert "ctx.rotate(yaw)" not in robot


def test_bev_cache_tracks_rgb_revisions_and_scene_resets():
    decode = _js_function_source("decodePerception")
    assert "snap.generation" in decode
    assert "snap.revision" in decode
    fit = _js_function_source("fitViewToContent")
    assert "observed_bounds_xy" in fit


def _f4_obstacles():
    """Real f4 obstacles [(x, y, r)] from its ground truth (target excluded)."""
    import yaml
    gt = yaml.safe_load((F4_XML.parent / "ground_truth.yaml").read_text())
    obstacles = []
    for name, obj in gt["objects"].items():
        if obj.get("role") == "target":
            continue
        if "dimensions_xyz_m" in obj:
            r = max(obj["dimensions_xyz_m"][:2]) / 2.0
        else:
            r = float(obj.get("radius_m", 0.2))
        obstacles.append((float(obj["position_xy_m"][0]),
                          float(obj["position_xy_m"][1]), r))
    return obstacles


# ---------------------------------------------------------------------------
# géométrie de scène réelle


def test_scene_objects_from_ground_truth_f4():
    objects, target, has_gt = scene_objects(F4_XML, gt_debug=True)
    assert has_gt
    roles = {o["name"]: o["role"] for o in objects}
    assert roles["cible"] == "target"
    assert roles["pedestal"] == "support"
    assert "obstacle_cube" in roles
    assert target is not None and target["name"] == "cible"
    assert "never visible" in target.get("unobservable", "")
    # empreintes réelles : pedestal box 0,35 m, cible cylindre r=0.12 (GT)
    by_name = {o["name"]: o for o in objects}
    assert by_name["pedestal"]["footprint_xy_m"] == [0.35, 0.35]
    assert by_name["cible"]["type"] == "cylinder"
    assert by_name["cible"]["radii_xy_m"] == pytest.approx([0.12, 0.12])


def test_scene_objects_default_scene_falls_back_to_recon_yaml():
    objects, target, has_gt = scene_objects(None, gt_debug=True)
    assert not has_gt
    assert len(objects) == 1 and objects[0]["role"] == "target"
    assert target is objects[0]
    assert objects[0]["footprint_xy_m"] == pytest.approx([0.2, 0.12])


def test_scene_without_geometry_is_honest():
    # une scène composée sans ground_truth (fichier absent) ne doit rien
    # inventer
    fake_xml = Path("/tmp/scene_sans_gt.xml")
    fake_xml.write_text("<mujoco/>")
    objects, target, has_gt = scene_objects(fake_xml, gt_debug=True)
    assert not has_gt and objects == [] and target is None


def test_map_bounds_cover_objects():
    objects, _t, _g = scene_objects(F4_XML, gt_debug=True)
    bounds = map_bounds(objects)
    for o in objects:
        assert bounds["x_min"] < o["center_xy_m"][0] < bounds["x_max"]
        assert bounds["y_min"] < o["center_xy_m"][1] < bounds["y_max"]


# ---------------------------------------------------------------------------
# validation pure (planificateur existant, marge 0,42 m inchangée)


def test_polygon_size_min_area_rectangle():
    poly = [[0, 0], [2, 0], [2, 1], [0, 1]]
    side_min, side_max = polygon_size_m(poly)
    assert (side_min, side_max) == (1.0, 2.0)


def test_validate_zone_ok_with_obstacles():
    obstacles = _f4_obstacles()
    result = validate_zone(
        [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]], 2.0,
        obstacles=obstacles, start_pose=(0.0, 0.0, 0.0))
    assert result["ok"]
    assert result["lane_count"] >= 1
    assert result["waypoints_total"] >= 2
    assert result["path_length_m"] > 0
    assert result["obstacles"]
    # le dégagement dessiné = rayon physique + politique partagée.
    for obstacle in result["obstacles"]:
        assert obstacle["clearance_m"] == \
            pytest.approx(obstacle["r"] + CLEARANCE_M, abs=1e-3)


def test_validate_zone_without_perception_fails_closed():
    result = validate_zone(
        [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]], 2.0)
    assert not result["ok"]
    assert result["code"] == "perception_unavailable"
    assert "unknown space" in result["message"]


def test_validate_zone_too_small_is_translated():
    result = validate_zone(
        [[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]], 2.0,
        obstacles=[])
    assert not result["ok"]
    assert result["code"] == "too_small"
    assert "Zone too small" in result["message"]
    assert "1.0 m" in result["message"]


def test_validate_zone_too_narrow_is_translated():
    # allée de 0,6 m : sous le minimum de 1 m, le planificateur refuse
    result = validate_zone(
        [[-1.5, -0.3], [1.5, -0.3], [1.5, 0.3], [-1.5, 0.3]], 2.0,
        obstacles=[])
    assert not result["ok"]
    assert result["code"] in ("too_narrow", "too_small")
    assert "too narrow" in result["message"] or "too small" in result["message"]
    # le jargon interne ne doit PAS fuiter
    assert "points d'allée" not in result["message"]


def test_friendly_plan_error_keeps_unknown_as_technical():
    code, message = friendly_plan_error("erreur inattendue du planificateur")
    assert code == "planner_error"
    assert message == "erreur inattendue du planificateur"


def test_validate_zone_empty_polygon():
    result = validate_zone([[0.0, 0.0], [1.0, 1.0]], 2.0, obstacles=[])
    assert not result["ok"] and result["code"] == "invalid_polygon"


# ---------------------------------------------------------------------------
# proposition automatique


def test_propose_zone_around_f4_target_is_feasible():
    import yaml
    gt = yaml.safe_load((F4_XML.parent / "ground_truth.yaml").read_text())
    target = dict(gt["objects"]["cible"])
    target["name"] = "cible"
    target["center_xy_m"] = gt["target"]["center_xyz_m"][:2]
    proposal = propose_zone_around(
        target["center_xy_m"][0], target["center_xy_m"][1], obj=target,
        obstacles=_f4_obstacles(), far_plane_m=2.0)
    assert proposal["ok"], proposal.get("message")
    # la proposition contient bien l'objet
    xs = [p[0] for p in proposal["polygon_map"]]
    ys = [p[1] for p in proposal["polygon_map"]]
    assert min(xs) <= target["center_xy_m"][0] <= max(xs)
    assert min(ys) <= target["center_xy_m"][1] <= max(ys)
    # bornes réelles du planificateur
    assert max(max(xs) - min(xs), max(ys) - min(ys)) <= 6.0


def test_propose_zone_on_free_floor_is_compact():
    proposal = propose_zone_around(
        0.0, 0.0, obj={"footprint_xy_m": [0.2, 0.12], "radii_xy_m": [0.1, 0.1]},
        obstacles=[], far_plane_m=2.0)
    assert proposal["ok"]
    side = max(proposal["size_xy_m"])
    assert 1.0 <= side <= 3.5   # reste bornée malgré le clearance G1 conservateur


# ---------------------------------------------------------------------------
# HTTP (fixture réutilisée de test_operator_ui_http)


@pytest.fixture()
def ui_app(tmp_path, monkeypatch):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    from g1_recon import zone_follow as zf_module
    from g1_recon.operator_ui import OperatorUI

    rclpy.try_shutdown()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    monkeypatch.setattr(zf_module, "obstacle_provider", lambda: [])
    node, server = _start_ui(tmp_path)
    from test_operator_ui_http import SimBackend, SimWalker, _wait_displayed
    sim = SimBackend()
    walker = SimWalker()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    sim.publish_frame()
    _wait_displayed(base_url)
    yield base_url, sim, walker
    walker.close()
    server.shutdown()
    server.server_close()
    sim.stop()
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.try_shutdown()


def _start_ui(tmp_path):
    import yaml as _yaml
    from http.server import ThreadingHTTPServer
    from rclpy.executors import SingleThreadedExecutor

    from g1_recon.operator_ui import OperatorUI
    repo_config = Path(__file__).resolve().parents[4] / \
        "config/operator_ui.yaml"
    if not repo_config.is_file():
        repo_config = Path("/workspace/config/operator_ui.yaml")
    cfg = _yaml.safe_load(repo_config.read_text())
    cfg["operator_ui"]["port"] = 0
    path = tmp_path / "operator_ui_test.yaml"
    path.write_text(_yaml.safe_dump(cfg))
    node = OperatorUI(config_path=str(path))
    server = ThreadingHTTPServer((node.cfg["host"], 0), node.make_handler())
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    return node, server


def _get_json(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def _post_json(url, payload):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_environment_map_reports_scene_and_robot_pose(ui_app):
    base_url, _sim, _walker = ui_app
    time.sleep(0.5)  # laisse un TF pelvis arriver
    m = _get_json(base_url + "/environment/map")
    assert m["scene"]["id"] is not None
    assert m["robot_radius_m"] == pytest.approx(0.55, abs=1e-3)
    assert m["safety_margin_m"] == pytest.approx(0.42, abs=1e-3)
    assert m["clearance_m"] == pytest.approx(0.97, abs=1e-3)
    assert m["min_zone_m"] == 1.0 and m["max_zone_m"] == 6.0
    assert m["camera"]["footprint"]["d_far_m"] > 0
    # SimWalker publie map->pelvis : la pose robot doit être réelle
    assert m["robot_pose"] is not None
    assert len(m["robot_pose"]) == 3
    assert m["robot_heading_xy"] == pytest.approx(
        heading_endpoint_xy(m["robot_pose"]), abs=1e-4)


def test_zone_validate_http_ok_and_refusal(ui_app):
    base_url, _sim, _walker = ui_app
    status, ok = _post_json(base_url + "/zone/validate", {
        "polygon_map": [[-1.5, -1.0], [1.5, -1.0], [1.5, 1.0], [-1.5, 1.0]]})
    assert status == 200 and ok["ok"]
    assert ok["lane_count"] >= 1 and ok["waypoints_total"] >= 2
    status, bad = _post_json(base_url + "/zone/validate", {
        "polygon_map": [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]]})
    assert status == 200 and not bad["ok"]
    assert bad["code"] == "too_small"
    assert "Zone too small" in bad["message"]


def test_zone_start_accepts_map_polygon_and_publishes_it(
        ui_app, monkeypatch):
    base_url, sim, _walker = ui_app
    monkeypatch.setenv("G1_ZONE_FOLLOW", "0")  # publication seule (test)
    polygon = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
    status, body = _post_json(base_url + "/zone",
                              {"polygon_map": polygon})
    assert status == 200 and body["ok"]
    assert sim.poly_event.wait(timeout=5.0)
    published = sim.polygons[-1]
    assert published.header.frame_id == "map"
    sent = {(round(p.x, 2), round(p.y, 2))
            for p in published.polygon.points}
    assert sent == {(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)}


def test_zone_start_refuses_too_small_map_polygon_with_french(ui_app):
    base_url, _sim, _walker = ui_app
    status, body = _post_json(base_url + "/zone", {
        "polygon_map": [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]]})
    assert status == 400
    assert "Zone too small" in body["error"]


def test_selection_propose_around_target(ui_app):
    base_url, _sim, _walker = ui_app
    status, body = _post_json(base_url + "/selection/propose", {})
    assert status == 200
    assert body["ok"], body.get("message")
    assert body["object"]["role"] == "target"
    assert body["polygon_map"]


def test_click_accepts_map_point(ui_app):
    base_url, _sim, _walker = ui_app
    status, body = _post_json(base_url + "/click",
                              {"point_map": [0.0, 0.0, 0.05],
                               "radius": 0.15})
    assert status == 200 and body["ok"]
    assert body["point_map"][0] == pytest.approx(0.0)
    assert body["source"] == "map_geometry"
